def main():
    import torch
    from pyqcu.testing import test_dslash_clover

# test_h5py_multithread(nthreads=4, dtype=torch.complex64, lat_size=[4, 4, 4, 8])
# test_import()
# test_lattice()
# test_dslash_wilson(with_data=True, support_parallel=True)
# test_dslash_wilson(with_data=True, support_parallel=False)
# test_dslash_wilson(with_data=False, support_parallel=False)
# test_dslash_wilson(with_data=False)
# test_dslash_clover()
# test_dslash_parity()
# test_solver(method='bistabcg', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 8])
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 8], max_level=1)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 8], max_level=2)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 16, 16], max_level=1)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 16, 16], max_level=2)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 16], max_level=1)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 16], max_level=2, num_restart=1)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 16], max_level=2, num_restart=3)
# test_solver(method='multigrid', dtype=torch.complex128,
#             lat_size=[8, 8, 8, 16], max_level=2, num_restart=5)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[8, 8, 8, 8], support_parity=False)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[8, 8, 8, 8], support_parity=True)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[8, 8, 8, 8], support_parity=False)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[8, 8, 8, 8], support_parity=True)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[8, 16, 16, 16], support_parity=False)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[8, 16, 16, 16], support_parity=True)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[8, 16, 16, 16], support_parity=False)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[8, 16, 16, 16], support_parity=True)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[16, 16, 16, 32], support_parity=False)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[16, 16, 16, 32], support_parity=True)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[16, 16, 16, 32], support_parity=False)
# test_solver(method='multigrid', dtype=torch.complex128,
#                    lat_size=[16, 16, 16, 32], support_parity=True)
# test_solver(method='bistabcg', dtype=torch.complex128,
#                    lat_size=[8, 8, 8, 16], support_parity=True)
# test_solver(method='multigrid', dtype=torch.complex128,device=torch.device('cuda'),
#                    lat_size=[8, 8, 8, 16], support_parity=True)
# test_solver(method='bistabcg', dtype=torch.complex128,device=torch.device('cuda'),
#                    lat_size=[8, 8, 8, 16], support_parity=True)
# test_solver(method='bistabcg', dtype=torch.complex64,device=torch.device('cuda'),
#                    lat_size=[8, 16, 16, 16], support_parity=True)
# test_smear_stout(device=torch.device('cpu'), dtype=torch.complex64)
    test_dslash_clover(with_data=False, device=torch.device(
        'cpu'), dtype=torch.complex64)
# test_smear_wuppertal(device=torch.device('cpu'))  # Triple-invariant regression (test16)


if __name__ == '__main__':
    main()
