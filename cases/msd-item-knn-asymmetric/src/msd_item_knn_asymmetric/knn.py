"""Exact item-based and user-based scoring (Aiolli 2013, code `PredSI`, `PredSIc`, `PredSU`) in numba.

Item-based score of candidate i for a user with visible songs V:
    r_i = n_i^(-alpha q) * sum_{j in V} n_j^(-(1 - alpha) q) * c_ij^q
One walk over the co-listening counts of each played song serves every configuration of a grid: the kernels
accumulate S[i, h] += c_ij^(q_h) * n_j^(-beta_h) for every "played-song side" h, and a final configuration g reads
S[i, h_g] * n_i^(-gamma_g). The asymmetric-cosine grid has h = g, beta = (1 - alpha) q, gamma = alpha q; ablation A2's
free exponents share one h per b and vary gamma = a q*.

Lists rank candidates by (score desc, training popularity desc, song index asc); when fewer than K songs have a
positive score the list is filled by popularity. Users are processed in interleaved chunks, one scratch set per chunk.
"""

import numpy as np
from numba import get_num_threads, njit, prange

QMAX = 8
TAU = 500
CT = 64  # co-listening counts up to CT read c^q n_j^-beta from a per-song table


def nchunks() -> int:
    return 4 * get_num_threads()




@njit(cache=True, nogil=True)
def topk(cand, val, m, poprank, K, out):
    """Write the K best of cand[:m] by (val desc, poprank asc) into out; return the count written."""
    if m <= K:
        n = m
        idx = np.arange(m)
    else:
        n = K
        kth = m - K
        thr = np.partition(val[:m], kth)[kth]
        idx = np.empty(K, np.int64)
        a = 0
        neq = 0
        for c in range(m):
            if val[c] > thr:
                idx[a] = c
                a += 1
            elif val[c] == thr:
                neq += 1
        eq = np.empty(neq, np.int64)
        e = 0
        for c in range(m):
            if val[c] == thr:
                eq[e] = c
                e += 1
        need = K - a
        if neq > need:
            pr = np.empty(neq, np.int64)
            for e in range(neq):
                pr[e] = poprank[cand[eq[e]]]
            eq = eq[np.argsort(pr)]
        for e in range(need):
            idx[a + e] = eq[e]
    pr = np.empty(n, np.int64)
    for t in range(n):
        pr[t] = poprank[cand[idx[t]]]
    o1 = np.argsort(pr)
    nv = np.empty(n)
    for t in range(n):
        nv[t] = -val[idx[o1[t]]]
    o2 = np.argsort(nv, kind="mergesort")
    for t in range(n):
        out[t] = cand[idx[o1[o2[t]]]]
    return n


@njit(cache=True, nogil=True)
def topk_fast(cand, val, m, poprank, K, out):
    """topk on the candidates at or above a threshold estimated from every 8th value (about 4K of them);
    exact, since whenever K or more values reach the threshold the K best are among them."""
    if m <= 32 * K:
        return topk(cand, val, m, poprank, K, out)
    sample = val[0:m:8].copy()
    kk = K // 2
    t = np.partition(sample, sample.size - kk)[sample.size - kk]
    m2 = 0
    for c in range(m):
        if val[c] >= t:
            m2 += 1
    if m2 < K:
        return topk(cand, val, m, poprank, K, out)
    c2 = np.empty(m2, cand.dtype)
    v2 = np.empty(m2)
    e = 0
    for c in range(m):
        if val[c] >= t:
            c2[e] = cand[c]
            v2[e] = val[c]
            e += 1
    return topk(c2, v2, m2, poprank, K, out)


@njit(cache=True, nogil=True)
def fill_pop(out, n, K, pop_order, nlist, vis, cand_mask, mark):
    """Append the most popular eligible songs to out[:n] until K; return the new length."""
    if n >= K:
        return n
    for t in range(n):
        mark[out[t]] = 1
    n0 = n
    p = 0
    while n < K and p < pop_order.size:
        i = pop_order[p]
        p += 1
        if nlist[i] == 0:
            break  # the popularity order ends with the songs no training user played
        if vis[i] or mark[i] or not cand_mask[i]:
            continue
        out[n] = i
        n += 1
    for t in range(n0):
        mark[out[t]] = 0
    return n


@njit(cache=True, nogil=True)
def ap_list(lst, n, hid, nh, tau):
    """Truncated average precision, Aiolli's `AP`: sum of precisions at hits, divided by min(|H|, tau)."""
    if nh == 0:
        return 0.0
    hits = 0
    s = 0.0
    for k in range(min(n, tau)):
        if hid[lst[k]]:
            hits += 1
            s += hits / (k + 1.0)
    return s / min(nh, tau)


@njit(cache=True, nogil=True)
def calibrate(s, h, theta):
    """`PredSIc.calibrate`: piecewise linear map with the song's positive-pair mean h at theta."""
    if s < h:
        return theta * s / h
    if s > h:
        return theta + (1.0 - theta) * (s - h) / (1.0 - h)
    return s




@njit(cache=True, nogil=True)
def _walk(j, uptr, uidx, sptr, sidx, skip, cnt, touched):
    """Co-listening counts c_ij for every i, by walking the listeners of j (leaving out user `skip`)."""
    nt = 0
    for p in range(sptr[j], sptr[j + 1]):
        v = sidx[p]
        if v == skip:
            continue
        for r in range(uptr[v], uptr[v + 1]):
            i = uidx[r]
            if cnt[i] == 0:
                touched[nt] = i
                nt += 1
            cnt[i] += 1
    return nt


@njit(cache=True, nogil=True)
def _is_pair(i, c, nj, H, hq, vis, hid, cand_mask, nlist, S, umark, ulist, nu, cq, fj, T, use_t, thc, thh, th_lo,
             th_w):
    if vis[i] or not cand_mask[i]:
        return nu
    nb = thc.size
    if nb > 0 and c >= 10 and nj >= 50 and nlist[i] >= 50:
        b = int((np.log10(c / nj) - th_lo) / th_w)
        b = min(max(b, 0), nb - 1)
        thc[b] += 1
        if hid[i]:
            thh[b] += 1
    if umark[i] == 0:
        umark[i] = 1
        ulist[nu] = i
        nu += 1
    base = i * H
    if use_t and c <= CT:
        tb = c * H
        for h in range(H):
            S[base + h] += T[tb + h]
    else:
        fc = float(c)
        for q in range(1, QMAX + 1):
            cq[q] = cq[q - 1] * fc
        for h in range(H):
            S[base + h] += cq[hq[h]] * fj[h]
    return nu


@njit(cache=True, nogil=True)
def _is_accumulate(q0, q1, qidx, vis, hid, sk, uptr, uidx, sptr, sidx, nlist, hq, hbeta, input_mask, cand_mask,
                   cnt, touched, S, umark, ulist, cq, fj, T, thc, thh, th_lo, th_w):
    """Add every played song's contribution to S; returns the number of candidates touched (listed in ulist).
    Counts are visited in song order (a dense scan when many songs are touched), so S is read sequentially."""
    H = hq.size
    n_songs = nlist.size
    nu = 0
    for p in range(q0, q1):
        j = qidx[p]
        if not input_mask[j]:
            continue
        nj = nlist[j] - (1 if sk >= 0 else 0)  # leave-own-user-out: j is in the user's history
        if nj < 1:
            continue
        nt = _walk(j, uptr, uidx, sptr, sidx, sk, cnt, touched)
        lnj = np.log(nj)
        for h in range(H):
            fj[h] = np.exp(-hbeta[h] * lnj)
        use_t = nt > 8 * CT
        if use_t:
            for c in range(1, CT + 1):
                lc = np.log(c)
                for h in range(H):
                    T[c * H + h] = np.exp(hq[h] * lc - hbeta[h] * lnj)
        if nt > n_songs // 16:
            for i in range(n_songs):
                c = cnt[i]
                if c == 0:
                    continue
                cnt[i] = 0
                nu = _is_pair(i, c, nj, H, hq, vis, hid, cand_mask, nlist, S, umark, ulist, nu, cq, fj, T, use_t,
                              thc, thh, th_lo, th_w)
        else:
            touched[:nt].sort()
            for k in range(nt):
                i = touched[k]
                c = cnt[i]
                cnt[i] = 0
                nu = _is_pair(i, c, nj, H, hq, vis, hid, cand_mask, nlist, S, umark, ulist, nu, cq, fj, T, use_t,
                              thc, thh, th_lo, th_w)
    ulist[:nu].sort()
    return nu


@njit(parallel=True, cache=True)
def item_kernel(qptr, qidx, hptr, hidx, skip, uptr, uidx, sptr, sidx, nlist, hq, hbeta, g_h, g_gamma, npow,
                h_cal, theta, input_mask, cand_mask, poprank, pop_order, K, mode, lists, ap, nfill, hscore,
                th_lo, th_w, th_cnt, th_hit, nch):
    """Item-based scoring for every query user.

    mode 0: AP of every configuration g (lists unused); 1: also write the lists; 2: write each hidden song's
    normalised score r/|V| for configuration 0 into hscore (leave-own-user-out with skip, for calibration);
    3: calibrated scores (`PredSIc`, per-song h_cal, NaN for songs without an estimate) with lists and AP.
    """
    nq = qptr.size - 1
    n_songs = nlist.size
    H = hq.size
    G = g_h.size
    for t in prange(nch):
        cnt = np.zeros(n_songs, np.int32)
        touched = np.empty(n_songs, np.int32)
        S = np.zeros(n_songs * H)
        umark = np.zeros(n_songs, np.uint8)
        ulist = np.empty(n_songs, np.int32)
        vis = np.zeros(n_songs, np.uint8)
        hid = np.zeros(n_songs, np.uint8)
        mark = np.zeros(n_songs, np.uint8)
        cand = np.empty(n_songs, np.int32)
        val = np.empty(n_songs)
        out = np.empty(K, np.int32)
        cq = np.ones(QMAX + 1)
        fj = np.empty(H)
        T = np.empty((CT + 1) * H)
        thc = th_cnt[t]
        thh = th_hit[t]
        for u in range(t, nq, nch):
            q0, q1 = qptr[u], qptr[u + 1]
            h0, h1 = hptr[u], hptr[u + 1]
            for p in range(q0, q1):
                vis[qidx[p]] = 1
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            sk = skip[u]
            nu = _is_accumulate(q0, q1, qidx, vis, hid, sk, uptr, uidx, sptr, sidx, nlist, hq, hbeta, input_mask,
                                cand_mask, cnt, touched, S, umark, ulist, cq, fj, T, thc, thh, th_lo, th_w)
            nv = q1 - q0
            if mode == 2:
                for p in range(h0, h1):
                    i = hidx[p]
                    s = 0.0
                    if umark[i]:
                        ne = nlist[i] - (1 if sk >= 0 else 0)
                        s = S[i * H + g_h[0]] * np.exp(-g_gamma[0] * np.log(ne)) / nv
                    hscore[p] = s
            else:
                for g in range(G):
                    hh = g_h[g]
                    m = 0
                    for c in range(nu):
                        i = ulist[c]
                        s = S[i * H + hh] * npow[g, i]
                        if mode == 3:
                            if np.isnan(h_cal[i]):
                                s = 0.0
                            else:
                                s = calibrate(s / nv, h_cal[i], theta)
                        if s > 0.0:
                            cand[m] = i
                            val[m] = s
                            m += 1
                    n = topk_fast(cand, val, m, poprank, K, out)
                    nfill[u, g] = K - n
                    n = fill_pop(out, n, K, pop_order, nlist, vis, cand_mask, mark)
                    if mode != 0:
                        for k in range(n):
                            lists[u, g, k] = out[k]
                    ap[u, g] = ap_list(out, n, hid, h1 - h0, TAU)
            for c in range(nu):
                i = ulist[c]
                umark[i] = 0
                for h in range(H):
                    S[i * H + h] = 0.0
            for p in range(q0, q1):
                vis[qidx[p]] = 0
            for p in range(h0, h1):
                hid[hidx[p]] = 0




@njit(cache=True, nogil=True)
def _us_accumulate(q0, q1, qidx, vis, uptr, uidx, sptr, sidx, ulen, g_al, g_q, cand_mask, ov, tl, S, umark,
                   ulist, wg):
    G = g_al.size
    nt = 0
    for p in range(q0, q1):
        j = qidx[p]
        for r in range(sptr[j], sptr[j + 1]):
            v = sidx[r]
            if ov[v] == 0:
                tl[nt] = v
                nt += 1
            ov[v] += 1
    lnv = np.log(q1 - q0)
    nu = 0
    for k in range(nt):
        v = tl[k]
        lo = np.log(ov[v])
        ov[v] = 0
        ll = np.log(ulen[v])
        for g in range(G):
            wg[g] = np.exp(g_q[g] * (lo - g_al[g] * lnv - (1.0 - g_al[g]) * ll))
        for r in range(uptr[v], uptr[v + 1]):
            i = uidx[r]
            if vis[i] or not cand_mask[i]:
                continue
            if umark[i] == 0:
                umark[i] = 1
                ulist[nu] = i
                nu += 1
            base = i * G
            for g in range(G):
                S[base + g] += wg[g]
    ulist[:nu].sort()
    return nu


@njit(parallel=True, cache=True)
def user_kernel(qptr, qidx, hptr, hidx, uptr, uidx, sptr, sidx, ulen, nlist, g_al, g_q, cand_mask, poprank,
                pop_order, K, mode, lists, ap, nfill, nch):
    """User-based scoring, w_uv = |V cap I(v)| / (|V|^a |I(v)|^(1-a)), score_i = sum_{v in U(i)} w_uv^q."""
    nq = qptr.size - 1
    n_songs = nlist.size
    n_users = ulen.size
    G = g_al.size
    for t in prange(nch):
        ov = np.zeros(n_users, np.int32)
        tl = np.empty(n_users, np.int32)
        S = np.zeros(n_songs * G)
        umark = np.zeros(n_songs, np.uint8)
        ulist = np.empty(n_songs, np.int32)
        vis = np.zeros(n_songs, np.uint8)
        hid = np.zeros(n_songs, np.uint8)
        mark = np.zeros(n_songs, np.uint8)
        cand = np.empty(n_songs, np.int32)
        val = np.empty(n_songs)
        out = np.empty(K, np.int32)
        wg = np.empty(G)
        for u in range(t, nq, nch):
            q0, q1 = qptr[u], qptr[u + 1]
            h0, h1 = hptr[u], hptr[u + 1]
            for p in range(q0, q1):
                vis[qidx[p]] = 1
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            nu = _us_accumulate(q0, q1, qidx, vis, uptr, uidx, sptr, sidx, ulen, g_al, g_q, cand_mask, ov, tl, S,
                                umark, ulist, wg)
            for g in range(G):
                m = 0
                for c in range(nu):
                    i = ulist[c]
                    s = S[i * G + g]
                    if s > 0.0:
                        cand[m] = i
                        val[m] = s
                        m += 1
                n = topk_fast(cand, val, m, poprank, K, out)
                nfill[u, g] = K - n
                n = fill_pop(out, n, K, pop_order, nlist, vis, cand_mask, mark)
                if mode != 0:
                    for k in range(n):
                        lists[u, g, k] = out[k]
                ap[u, g] = ap_list(out, n, hid, h1 - h0, TAU)
            for c in range(nu):
                i = ulist[c]
                umark[i] = 0
                for g in range(G):
                    S[i * G + g] = 0.0
            for p in range(q0, q1):
                vis[qidx[p]] = 0
            for p in range(h0, h1):
                hid[hidx[p]] = 0




@njit(parallel=True, cache=True)
def neighbour_kernel(qptr, qidx, hptr, hidx, uptr, uidx, sptr, sidx, nlist, alphas, ks, cand_mask, poprank,
                     pop_order, K, ap, nch):
    """Item-based with q = 1 and a hard neighbourhood: each played song j adds w_ij only for its k most similar
    songs (ranked among all songs other than j by w_ij = c_ij / (n_i^a n_j^(1-a)), ties by popularity)."""
    nq = qptr.size - 1
    n_songs = nlist.size
    NA = alphas.size
    NK = ks.size
    G = NA * NK
    kmax = ks.max()
    for t in prange(nch):
        cnt = np.zeros(n_songs, np.int32)
        touched = np.empty(n_songs, np.int32)
        S = np.zeros(n_songs * G)
        umark = np.zeros(n_songs, np.uint8)
        ulist = np.empty(n_songs, np.int32)
        vis = np.zeros(n_songs, np.uint8)
        hid = np.zeros(n_songs, np.uint8)
        mark = np.zeros(n_songs, np.uint8)
        cand = np.empty(n_songs, np.int32)
        val = np.empty(n_songs)
        nb = np.empty(kmax, np.int32)
        out = np.empty(K, np.int32)
        for u in range(t, nq, nch):
            q0, q1 = qptr[u], qptr[u + 1]
            h0, h1 = hptr[u], hptr[u + 1]
            for p in range(q0, q1):
                vis[qidx[p]] = 1
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            nu = 0
            for p in range(q0, q1):
                j = qidx[p]
                nj = nlist[j]
                if nj < 1:
                    continue
                nt = _walk(j, uptr, uidx, sptr, sidx, -1, cnt, touched)
                lnj = np.log(nj)
                for a in range(NA):
                    m = 0
                    for k in range(nt):
                        i = touched[k]
                        if i == j:
                            continue
                        cand[m] = i
                        val[m] = cnt[i] * np.exp(-alphas[a] * np.log(nlist[i]) - (1.0 - alphas[a]) * lnj)
                        m += 1
                    n = topk(cand, val, m, poprank, kmax, nb)
                    for r in range(n):
                        i = nb[r]
                        if vis[i] or not cand_mask[i]:
                            continue
                        w = cnt[i] * np.exp(-alphas[a] * np.log(nlist[i]) - (1.0 - alphas[a]) * lnj)
                        if umark[i] == 0:
                            umark[i] = 1
                            ulist[nu] = i
                            nu += 1
                        for kk in range(NK):
                            if r < ks[kk]:
                                S[i * G + a * NK + kk] += w
                for k in range(nt):
                    cnt[touched[k]] = 0
            for g in range(G):
                m = 0
                for c in range(nu):
                    i = ulist[c]
                    s = S[i * G + g]
                    if s > 0.0:
                        cand[m] = i
                        val[m] = s
                        m += 1
                n = topk_fast(cand, val, m, poprank, K, out)
                n = fill_pop(out, n, K, pop_order, nlist, vis, cand_mask, mark)
                ap[u, g] = ap_list(out, n, hid, h1 - h0, TAU)
            for c in range(nu):
                i = ulist[c]
                umark[i] = 0
                for g in range(G):
                    S[i * G + g] = 0.0
            for p in range(q0, q1):
                vis[qidx[p]] = 0
            for p in range(h0, h1):
                hid[hidx[p]] = 0




@njit(parallel=True, cache=True)
def linear_kernel(qptr, qidx, hptr, hidx, uptr, uidx, sptr, sidx, nlist, ulen, alpha, q, alpha_u, q_u, p_is,
                  poprank, pop_order, K, ap, nch):
    """Linear aggregation (RecSys Section 4.3.2): each ranker's scores over the candidates normalised to sum 1,
    then p_is * item-based + (1 - p_is) * user-based."""
    nq = qptr.size - 1
    n_songs = nlist.size
    n_users = ulen.size
    hq = np.array([q], np.int64)
    hbeta = np.array([(1.0 - alpha) * q])
    g_al = np.array([alpha_u])
    g_q = np.array([float(q_u)])
    allm = np.ones(n_songs, np.bool_)
    for t in prange(nch):
        cnt = np.zeros(n_songs, np.int32)
        touched = np.empty(n_songs, np.int32)
        SI = np.zeros(n_songs)
        SU = np.zeros(n_songs)
        mI = np.zeros(n_songs, np.uint8)
        mU = np.zeros(n_songs, np.uint8)
        lI = np.empty(n_songs, np.int32)
        lU = np.empty(n_songs, np.int32)
        ov = np.zeros(n_users, np.int32)
        tl = np.empty(n_users, np.int32)
        vis = np.zeros(n_songs, np.uint8)
        hid = np.zeros(n_songs, np.uint8)
        mark = np.zeros(n_songs, np.uint8)
        cand = np.empty(n_songs, np.int32)
        val = np.empty(n_songs)
        tot = np.zeros(n_songs)
        out = np.empty(K, np.int32)
        cq = np.ones(QMAX + 1)
        fj = np.empty(1)
        T = np.empty(CT + 1)
        wg = np.empty(1)
        thc = np.zeros(0, np.int64)
        for u in range(t, nq, nch):
            q0, q1 = qptr[u], qptr[u + 1]
            h0, h1 = hptr[u], hptr[u + 1]
            for p in range(q0, q1):
                vis[qidx[p]] = 1
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            nI = _is_accumulate(q0, q1, qidx, vis, hid, -1, uptr, uidx, sptr, sidx, nlist, hq, hbeta, allm, allm,
                                cnt, touched, SI, mI, lI, cq, fj, T, thc, thc, 0.0, 1.0)
            nU = _us_accumulate(q0, q1, qidx, vis, uptr, uidx, sptr, sidx, ulen, g_al, g_q, allm, ov, tl, SU, mU,
                                lU, wg)
            sI = 0.0
            for c in range(nI):
                i = lI[c]
                SI[i] *= np.exp(-alpha * q * np.log(nlist[i]))
                sI += SI[i]
            sU = 0.0
            for c in range(nU):
                sU += SU[lU[c]]
            m = 0
            for c in range(nI):
                i = lI[c]
                tot[i] += p_is * SI[i] / sI
                if mark[i] == 0:
                    mark[i] = 1
                    cand[m] = i
                    m += 1
            for c in range(nU):
                i = lU[c]
                tot[i] += (1.0 - p_is) * SU[i] / sU
                if mark[i] == 0:
                    mark[i] = 1
                    cand[m] = i
                    m += 1
            for c in range(m):
                val[c] = tot[cand[c]]
                mark[cand[c]] = 0
            n = topk_fast(cand, val, m, poprank, K, out)
            n = fill_pop(out, n, K, pop_order, nlist, vis, allm, mark)
            ap[u] = ap_list(out, n, hid, h1 - h0, TAU)
            for c in range(m):
                tot[cand[c]] = 0.0
            for c in range(nI):
                i = lI[c]
                SI[i] = 0.0
                mI[i] = 0
            for c in range(nU):
                i = lU[c]
                SU[i] = 0.0
                mU[i] = 0
            for p in range(q0, q1):
                vis[qidx[p]] = 0
            for p in range(h0, h1):
                hid[hidx[p]] = 0




@njit(parallel=True, cache=True)
def popularity_kernel(qptr, qidx, hptr, hidx, nlist, pop_order, cand_mask, K, lists, ap, nch):
    nq = qptr.size - 1
    n_songs = nlist.size
    for t in prange(nch):
        vis = np.zeros(n_songs, np.uint8)
        hid = np.zeros(n_songs, np.uint8)
        mark = np.zeros(n_songs, np.uint8)
        out = np.empty(K, np.int32)
        for u in range(t, nq, nch):
            q0, q1 = qptr[u], qptr[u + 1]
            h0, h1 = hptr[u], hptr[u + 1]
            for p in range(q0, q1):
                vis[qidx[p]] = 1
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            n = fill_pop(out, 0, K, pop_order, nlist, vis, cand_mask, mark)
            for k in range(n):
                lists[u, k] = out[k]
            ap[u] = ap_list(out, n, hid, h1 - h0, TAU)
            for p in range(q0, q1):
                vis[qidx[p]] = 0
            for p in range(h0, h1):
                hid[hidx[p]] = 0




def _csr_parts(m):
    return m.indptr.astype(np.int64), m.indices.astype(np.int32)


def asym_grid(alphas, qs):
    """Configurations (alpha, q) of the asymmetric cosine; side h equals final configuration g."""
    cfg = [(float(a), int(q)) for q in qs for a in alphas]
    return cfg


def item_scores(tr, vis, hid, cfg=None, *, side=None, final=None, K=TAU, mode=0, skip=None, input_mask=None,
                cand_mask=None, h_cal=None, theta=0.5, theory_bins=0, th_lo=0.0, th_w=1.0):
    """Run the item-based kernel. Either cfg = [(alpha, q), ...] (asymmetric cosine), or side = [(q, beta), ...]
    and final = [(h, gamma), ...] (free exponents). Returns dict with ap (nq, G), lists, nfill, hscore, theory."""
    if cfg is not None:
        side = [(q, (1.0 - a) * q) for a, q in cfg]
        final = [(h, a * q) for h, (a, q) in enumerate(cfg)]
    hq = np.array([s[0] for s in side], np.int64)
    assert hq.max() <= QMAX
    hbeta = np.array([s[1] for s in side], np.float64)
    g_h = np.array([f[0] for f in final], np.int64)
    g_gamma = np.array([f[1] for f in final], np.float64)
    n_songs = tr.n.size
    lnn = np.log(np.maximum(tr.n, 1)).astype(np.float64)
    npow = np.exp(-g_gamma[:, None] * lnn[None, :]) if mode != 2 else np.zeros((1, 1))
    qptr, qidx = _csr_parts(vis)
    hptr, hidx = _csr_parts(hid)
    nq = qptr.size - 1
    G = g_h.size
    ones = np.ones(n_songs, np.bool_)
    lists = np.zeros((nq, G, K) if mode in (1, 3) else (1, 1, 1), np.int32)
    ap = np.zeros((nq, G))
    nfill = np.zeros((nq, G), np.int32)
    hscore = np.zeros(hidx.size if mode == 2 else 0)
    nch = nchunks()
    th_cnt = np.zeros((nch, theory_bins), np.int64)
    th_hit = np.zeros((nch, theory_bins), np.int64)
    item_kernel(qptr, qidx, hptr, hidx, np.full(nq, -1, np.int64) if skip is None else skip.astype(np.int64),
                tr.uptr, tr.uidx, tr.sptr, tr.sidx, tr.n, hq, hbeta, g_h, g_gamma, npow,
                np.zeros(1) if h_cal is None else h_cal, theta, ones if input_mask is None else input_mask,
                ones if cand_mask is None else cand_mask, tr.poprank, tr.pop_order, K, mode, lists, ap, nfill,
                hscore, th_lo, th_w, th_cnt, th_hit, nch)
    return {"ap": ap, "lists": lists, "nfill": nfill, "hscore": hscore,
            "th_cnt": th_cnt.sum(0), "th_hit": th_hit.sum(0)}


def user_scores(tr, vis, hid, cfg, K=TAU, mode=0, cand_mask=None):
    """cfg = [(alpha_U, q_U), ...]."""
    qptr, qidx = _csr_parts(vis)
    hptr, hidx = _csr_parts(hid)
    nq = qptr.size - 1
    G = len(cfg)
    lists = np.zeros((nq, G, K) if mode == 1 else (1, 1, 1), np.int32)
    ap = np.zeros((nq, G))
    nfill = np.zeros((nq, G), np.int32)
    user_kernel(qptr, qidx, hptr, hidx, tr.uptr, tr.uidx, tr.sptr, tr.sidx, tr.ulen, tr.n,
                np.array([c[0] for c in cfg], np.float64), np.array([c[1] for c in cfg], np.float64),
                np.ones(tr.n.size, np.bool_) if cand_mask is None else cand_mask, tr.poprank, tr.pop_order, K, mode,
                lists, ap, nfill, nchunks())
    return {"ap": ap, "lists": lists, "nfill": nfill}


def neighbour_scores(tr, vis, hid, alphas, ks):
    qptr, qidx = _csr_parts(vis)
    hptr, hidx = _csr_parts(hid)
    nq = qptr.size - 1
    ap = np.zeros((nq, len(alphas) * len(ks)))
    neighbour_kernel(qptr, qidx, hptr, hidx, tr.uptr, tr.uidx, tr.sptr, tr.sidx, tr.n,
                     np.asarray(alphas, np.float64), np.asarray(ks, np.int64), np.ones(tr.n.size, np.bool_),
                     tr.poprank, tr.pop_order, TAU, ap, nchunks())
    return ap


def linear_blend(tr, vis, hid, alpha, q, alpha_u, q_u, p_is):
    qptr, qidx = _csr_parts(vis)
    hptr, hidx = _csr_parts(hid)
    ap = np.zeros(qptr.size - 1)
    linear_kernel(qptr, qidx, hptr, hidx, tr.uptr, tr.uidx, tr.sptr, tr.sidx, tr.n, tr.ulen, alpha, q, alpha_u,
                  q_u, p_is, tr.poprank, tr.pop_order, TAU, ap, nchunks())
    return ap


def popularity(tr, vis, hid, K=TAU, cand_mask=None):
    qptr, qidx = _csr_parts(vis)
    hptr, hidx = _csr_parts(hid)
    nq = qptr.size - 1
    lists = np.zeros((nq, K), np.int32)
    ap = np.zeros(nq)
    popularity_kernel(qptr, qidx, hptr, hidx, tr.n, tr.pop_order,
                      np.ones(tr.n.size, np.bool_) if cand_mask is None else cand_mask, K, lists, ap, nchunks())
    return {"ap": ap, "lists": lists}
