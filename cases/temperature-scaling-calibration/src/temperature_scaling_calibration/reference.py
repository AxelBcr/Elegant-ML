"""Source numbers used as targets. Kull et al. (2019) print a rank as the last digit of every table entry; the
values below drop it (0.390986 with rank 6 is 0.39098)."""

# Kull Table 13 (log-loss): Uncal, TempS, VecS, MS-ODIR.
KULL_NLL = {
    "c10_resnet110": (0.35827, 0.20926, 0.20595, 0.20375),
    "c10_resnet110_SD": (0.30325, 0.17760, 0.17549, 0.17537),
    "c10_resnet_wide32": (0.38170, 0.19148, 0.18276, 0.18165),
    "c10_densenet40": (0.42821, 0.22509, 0.22270, 0.22240),
    "c10_lenet5": (0.82326, 0.80031, 0.74704, 0.74262),
    "c100_resnet110": (1.69371, 1.09169, 1.08916, 1.07370),
    "c100_resnet110_SD": (1.35250, 0.94214, 0.92341, 0.92731),
    "c100_resnet_wide32": (1.80215, 0.94453, 0.93650, 0.93273),
    "c100_densenet40": (2.01740, 1.05713, 1.05831, 1.05084),
    "c100_lenet5": (2.78365, 2.64979, 2.51590, 2.48670),
    "SVHN_resnet152_SD": (0.08542, 0.07861, 0.08124, 0.08100),
}
# Kull Table 15 (confidence-ECE, 15 bins, as a probability): Uncal, TempS, VecS, MS-ODIR.
KULL_ECE = {
    "c10_resnet110": (0.04750, 0.01132, 0.01130, 0.01059),
    "c10_resnet110_SD": (0.04113, 0.00555, 0.00579, 0.00566),
    "c10_resnet_wide32": (0.04505, 0.00784, 0.00769, 0.00727),
    "c10_densenet40": (0.05500, 0.00946, 0.01018, 0.00988),
    "c10_lenet5": (0.05180, 0.01665, 0.01310, 0.01468),
    "c100_resnet110": (0.18480, 0.02380, 0.02693, 0.02735),
    "c100_resnet110_SD": (0.15861, 0.01214, 0.01296, 0.02246),
    "c100_resnet_wide32": (0.18784, 0.01472, 0.01718, 0.02581),
    "c100_densenet40": (0.21156, 0.00902, 0.01224, 0.02197),
    "c100_lenet5": (0.12125, 0.01499, 0.01294, 0.01407),
    "SVHN_resnet152_SD": (0.00862, 0.00607, 0.00595, 0.00604),
}
# Kull Table 18 (error rate, %), Uncal.
KULL_ERR = {
    "c10_resnet110": 6.44000, "c10_resnet110_SD": 5.96000, "c10_resnet_wide32": 6.07000, "c10_densenet40": 7.58000,
    "c10_lenet5": 27.26000, "c100_resnet110": 28.52000, "c100_resnet110_SD": 27.17000,
    "c100_resnet_wide32": 26.18000, "c100_densenet40": 30.00000, "c100_lenet5": 66.41000,
    "SVHN_resnet152_SD": 1.84773,
}
# Guo Table 1, mean over the 11 matching rows of ECE(m) - ECE(TS), in ECE points.
GUO_DBAR = {"HB": 0.93, "Iso": 1.50, "BBQ": 1.44, "VS": 0.07, "MS": 8.93}
