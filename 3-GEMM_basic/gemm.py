import numpy as np
import sys
import os
import subprocess


def main():
    if len(sys.argv) != 4:
        print("Usage: python gemm.py <n> <k> <m>, for example: 1024 7168 512")
        sys.exit(1)
    
    n = int(sys.argv[1])
    k = int(sys.argv[2])
    m = int(sys.argv[3])
    
    # Generate random matrices
    A = np.random.rand(n, k).astype(np.float32)
    B = np.random.rand(k, m).astype(np.float32)
    
    # Write to inputs.txt
    with open('inputs.txt', 'w') as f:
        f.write(f"{n} {k} {m}\n")
        np.savetxt(f, A, fmt='%.6f')
        np.savetxt(f, B, fmt='%.6f')
    
    subprocess.run(['./gemm'])

    # Check for outputs.txt
    if os.path.exists('outputs.txt'):
        # Read expected result
        with open('outputs.txt', 'r') as f:
            lines = f.readlines()
            expected = np.loadtxt(lines[1:], dtype=np.float32).reshape((n,m))  # Skip first line if it's dimensions
        
        # Compute actual result
        actual = A @ B
        
        # Compare
        if np.allclose(actual, expected, atol=1e-5):
            print("正确")
        else:
            print("结果不匹配")
            diff = np.abs(actual - expected)
            max_diff = np.max(diff)
            print(f"最大差异: {max_diff}")
            indices = np.where(diff > 1e-5)
            if len(indices[0]) > 0:
                print("不匹配的位置 (最多显示前10个):")
                for i, j in zip(indices[0][:10], indices[1][:10]):
                    print(f"位置 ({i},{j}): 期望 {expected[i,j]:.6f}, 实际 {actual[i,j]:.6f}, 差异 {diff[i,j]:.6f}")
                if len(indices[0]) > 10:
                    print("... 还有更多")
    else:
        print("inputs.txt 已生成，无 outputs.txt 进行比较")

if __name__ == "__main__":
    main()
