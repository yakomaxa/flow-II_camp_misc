from pymol import _cmd

result = _cmd.cuda_test()

print("CUDA result:", result)

assert result == 42

print("PyMOL CUDA smoke test: PASS")
