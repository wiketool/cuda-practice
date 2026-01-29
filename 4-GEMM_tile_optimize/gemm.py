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
    
    # 生成随机矩阵
    A = np.random.rand(n, k).astype(np.float32)
    B = np.random.rand(k, m).astype(np.float32)
    
    # 写入 inputs.txt
    with open('inputs.txt', 'w') as f:
        f.write(f"{n} {k} {m}\n")
        np.savetxt(f, A, fmt='%.6f')
        np.savetxt(f, B, fmt='%.6f')
    
    # 运行 C++/CUDA 程序
    subprocess.run(['./gemm'])

    # 检查 outputs.txt
    if os.path.exists('outputs.txt'):
        with open('outputs.txt', 'r') as f:
            lines = f.readlines()
            expected = np.loadtxt(lines[1:], dtype=np.float32).reshape((n, m))
        
        actual = A @ B
        
        # --- 修改部分：设置相对误差阈值 ---
        rel_tol = 1e-3  # 设定相对误差阈值，例如 0.1%
        
        # 计算绝对差异
        diff = np.abs(actual - expected)
        # 计算相对差异 (分母加上极小值防止除以0)
        rel_diff = diff / (np.abs(expected) + 1e-8)
        
        # 找出相对差异超过阈值的位置
        mask = rel_diff > rel_tol
        indices = np.where(mask)
        
        if len(indices[0]) == 0:
            print(f"正确 (相对误差均在 {rel_tol} 以内)")
        else:
            print(f"结果不匹配 (相对误差超过 {rel_tol})")
            max_rel_diff = np.max(rel_diff)
            print(f"最大相对差异: {max_rel_diff:.6e}")
            
            print("不匹配的位置 (最多显示前10个):")
            for i, j in zip(indices[0][:10], indices[1][:10]):
                print(f"位置 ({i},{j}): 期望 {expected[i,j]:.6f}, 实际 {actual[i,j]:.6f}, "
                      f"相对差异 {rel_diff[i,j]:.6e}")
            
            if len(indices[0]) > 10:
                print("... 还有更多")
    else:
        print("inputs.txt 已生成，未找到 outputs.txt 进行比较")

if __name__ == "__main__":
    main()