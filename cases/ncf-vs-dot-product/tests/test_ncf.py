import torch

from ncf_vs_dot_product import ncf

U, I = 6040, 3706


def test_parameter_counts():
    assert ncf.n_params(ncf.gmf(U, I, 64)) == 623_809
    assert ncf.n_params(ncf.mlp(U, I, (256, 128, 64))) == 1_288_705
    assert ncf.n_params(ncf.neumf(U, I, 64, (256, 128, 64))) == 1_912_513


def test_pretrained_neumf_averages_the_two_logits():
    torch.manual_seed(0)
    g, m = ncf.gmf(U, I, 64), ncf.mlp(U, I)
    with torch.no_grad():  # move the heads away from their initialisation so the check is not trivial
        for net in (g, m):
            net.out.bias.fill_(0.3)
            for p in net.parameters():
                p.add_(0.05 * torch.randn_like(p))
    n = ncf.neumf_from_pretrained(g, m)
    u, i = torch.randint(0, U, (1000,)), torch.randint(0, I, (1000,))
    with torch.no_grad():
        assert torch.allclose(n(u, i), 0.5 * (g(u, i) + m(u, i)), atol=1e-6)


def test_gmf_rescaling_leaves_outputs_and_shrinks_the_penalty():
    torch.manual_seed(1)
    g = ncf.gmf(50, 40, 8)
    u, i = torch.randint(0, 50, (200,)), torch.randint(0, 40, (200,))
    a = 3.0
    with torch.no_grad():
        before = g(u, i).clone()
        pen = g.bodies[0].P.weight.pow(2).sum() + g.bodies[0].Q.weight.pow(2).sum()
        g.bodies[0].P.weight.div_(a)
        g.bodies[0].Q.weight.div_(a)
        g.out.weight.mul_(a * a)
        assert torch.allclose(g(u, i), before, atol=1e-6)
        pen_after = g.bodies[0].P.weight.pow(2).sum() + g.bodies[0].Q.weight.pow(2).sum()
        assert torch.isclose(pen_after, pen / a ** 2)
