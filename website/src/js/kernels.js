// Loop nests that Scorch generates for scorch.einsum("ij,j->i", A, x, format="d")
// with A the 4 x 6 example matrix in each format. Written by website/figures/kernels.py;
// generated comments and blank lines are removed, the code is otherwise unchanged.
window.SCORCH_KERNELS = {
 "ds": "#pragma omp parallel for num_threads(scorch_nthreads(A1_pos[A0_size], A0_size)) schedule(dynamic, scorch_chunk(A0_size, A1_pos[A0_size]))\nfor (int64_t i = 0; i < A0_size; i++) {\n  int pA0 = i;\n  int pC0 = i;\n  int pA1_end = A1_pos[pA0 + 1];\n  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {\n    int j = A1_crd[pA1];\n    int pB0 = j;\n    C_values[pC0] += A_val[pA1] * B_val[j];\n  }\n}",
 "ss": "int pA0_end = A0_pos[1];\n#pragma omp parallel for num_threads(scorch_nthreads(-1, pA0_end)) schedule(dynamic, scorch_chunk(pA0_end, -1))\nfor (int pA0 = A0_pos[0]; pA0 < pA0_end; pA0++) {\n  int i = A0_crd[pA0];\n  int pC0 = i;\n  int pA1_end = A1_pos[pA0 + 1];\n  for (int pA1 = A1_pos[pA0]; pA1 < pA1_end; pA1++) {\n    int j = A1_crd[pA1];\n    int pB0 = j;\n    C_values[pC0] += A_val[pA1] * B_val[j];\n  }\n}",
 "oo": "int pA0_end = A0_crd_length;\nint pA1_end = 0;\nfor (int pA0 = 0; pA0 < pA0_end; pA0 = pA1_end) {\n  int i = A0_crd[pA0];\n  pA1_end = pA0 + 1;\n  while (pA1_end < pA0_end && A0_crd[pA1_end] == i) {\n    pA1_end++;\n  }\n  int pC0 = i;\n  for (int pA1 = pA0; pA1 < pA1_end; pA1++) {\n    int j = A1_crd[pA1];\n    int pB0 = j;\n    C_values[pC0] += A_val[pA1] * B_val[j];\n  }\n}"
};
