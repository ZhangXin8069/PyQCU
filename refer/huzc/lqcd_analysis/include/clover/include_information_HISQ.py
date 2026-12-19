class Inform_hisq_U:
        #*   0.a11s24t48
        #*   1.a09s32t64
        #*   2.a07s32t64
        #*   3.a05s48t96

    def __init__(self, ens):
        self.ensembles = {

            0: {
                "cfg_name":   "s32t48_beta7.29_ml0.00472ms0.04721mc0.5555",
                "cfg_bfn":    "c32P22",
                "nx":         32,
                "nt":         48,
                "beta":       "7.29",
                "lattice":    0.1084,
                "ml_sea":     "0.00472",
                "ms_sea":     "0.04721",
                "mc_sea":     "0.5555",
                "ml_clover": "-0.19463",
                "ms_clover": "-0.15281",
                "vI0":        "0.951479",
                "ZV":         "1",
                "ZAV":        "1",
                "ZTV":        "1",
                "Zml":        "1", 
                "Zms":        "1",
            },

            1: {
                "cfg_name":   "s24t48_beta7.29_ml0.00472ms0.04721mc0.5555",
                "cfg_bfn":    "c24P22",
                "nx":         24,
                "nt":         48,
                "beta":       "7.29",
                "lattice":    0.1084,
                "ml_sea":     "0.00472",
                "ms_sea":     "0.04721",
                "mc_sea":     "0.5555",
                "ml_clover":  "-0.19463",
                "ms_clover":  "-0.15281",
                "vI0":        "0.9862445028063807",     # HYP smearing
                "ZV":         "1",
                "ZAV":        "1",
                "ZTV":        "1",
                "Zml":        "1", 
                "Zms":        "1",
            },
            2: {
                "cfg_name":   "s32t48_beta7.29_ml0.00472ms0.04721mc0.5555",
                "cfg_bfn":    "c32P22",
                "nx":         32,
                "nt":         48,
                "beta":       "7.29",
                "lattice":    0.1084,
                "ml_sea":     "0.00472",
                "ms_sea":     "0.04721",
                "mc_sea":     "0.5555",
                "ml_clover":  "-0.19463",
                "ms_clover":  "-0.15281",
                "vI0":        "0.9862445028063807",     # HYP smearing
                "ZV":         "1",
                "ZAV":        "1",
                "ZTV":        "1",
                "Zml":        "1", 
                "Zms":        "1",
            },









        }

        # Physical constants
        self.physical_cons = {
            'fm2GeV': 0.1973                        # fm^(-1)GeV^(-1)
        }

        # Set current ensemble properties
        self.ens      = ens
        ensemble      = self.ensembles[ens]
        self.cfg_name = ensemble["cfg_name"]
        self.cfg_bfn  = ensemble["cfg_bfn"]
        self.Lx       = ensemble["nx"]
        self.Ly       = ensemble["nx"]
        self.Lz       = ensemble["nx"]
        self.Lt       = ensemble["nt"]
        self.size     = [self.Lx, self.Ly, self.Lz, self.Lt]
        self.cfg_size = self.size
        self.beta     = ensemble["beta"]
        self.ml       = ensemble["ml_sea"]
        self.ms       = ensemble["ms_sea"]
        self.ml_cl    = ensemble["ml_clover"]
        self.ms_cl    = ensemble["ms_clover"]
        self.a        = ensemble["lattice"]
        self.vI0      = ensemble["vI0"]
        self.ZV       = float(ensemble["ZV"])
        self.ZA       = float(ensemble["ZAV"]) * float(ensemble["ZV"])
        self.ZT       = float(ensemble["ZTV"]) * float(ensemble["ZV"])
        self.Zml      = float(ensemble["Zml"]) 
        self.Zms      = float(ensemble["Zms"]) 

