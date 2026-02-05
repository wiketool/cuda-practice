import torch
import numpy as np
import sys
import os
import subprocess

def conv2d_torch(input_matrix, kernel, stride=1, padding=0):
    """
    Perform 2D convolution using PyTorch for GPU acceleration
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_tensor = torch.tensor(input_matrix, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
    kernel_tensor = torch.tensor(kernel, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    # Calculate output dimensions to match CUDA implementation
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape
    output_height = (input_height + 2 * padding - kernel_height) // stride + 1
    output_width = (input_width + 2 * padding - kernel_width) // stride + 1

    conv_layer = torch.nn.Conv2d(1, 1, (kernel_height, kernel_width), stride=stride, padding=padding, bias=False).to(device)
    conv_layer.weight.data = kernel_tensor

    with torch.no_grad():
        output_tensor = conv_layer(input_tensor)

    # Ensure output matches calculated dimensions
    return output_tensor.squeeze(0).squeeze(0).cpu().numpy()[:output_height, :output_width]

def generate_test_data(input_width, input_height, kernel_size, stride, padding):
    """
    Generate random input image and kernel, and write to inputs.bin
    """
    input_image = np.random.rand(input_height, input_width).astype(np.float32)
    kernel = np.random.rand(kernel_size, kernel_size).astype(np.float32)

    with open('inputs.txt', 'w') as f:
        f.write(f"{input_width} {input_height}\n")
        f.write(f"{padding} {stride}\n")

    with open('inputs.bin', 'wb') as f:
        f.write(input_image.tobytes())
        f.write(kernel.tobytes())

    return input_image, kernel

def main():
    # 你的 CUDA 程序文件名（确保它在同一目录下）
    cuda_executable = "./conv" 
    
    test_cases = [
        (1024, 1024, 5, 1, 0),
        (2048, 2048, 5, 2, 1),
        (4096, 4096, 5, 1, 2),
        (8192, 8192, 5, 2, 0),
        (8192*4, 8192*4, 5, 1, 2),
    ]

    for idx, (input_width, input_height, kernel_size, stride, padding) in enumerate(test_cases):
        print(f"--- Test Case {idx + 1} ---")
        
        # 1. 生成输入数据
        input_image, kernel = generate_test_data(input_width, input_height, kernel_size, stride, padding)
        print(f"Generated data for {input_width}x{input_height}")

        # 2. 自动调用 CUDA 程序
        try:
            # check=True 会在程序返回非零退出码时抛出异常
            subprocess.run([cuda_executable], check=True)
            print("CUDA execution completed.")
        except subprocess.CalledProcessError as e:
            print(f"Error running CUDA program: {e}")
            continue
        except FileNotFoundError:
            print(f"Executable '{cuda_executable}' not found. Did you compile it?")
            break

        # 3. 读取 CUDA 输出
        try:
            with open('outputs.txt', 'r') as f:
                lines = f.readlines()
                if not lines: raise ValueError("outputs.txt is empty")
                
                output_width, output_height = map(int, lines[0].strip().split())

            with open('outputs.bin', 'rb') as f:
                output_values = np.frombuffer(f.read(), dtype=np.float32)
                cuda_output = output_values.reshape((output_height, output_width))
        except (FileNotFoundError, ValueError, IndexError) as e:
            print(f"Failed to read outputs.bin: {e}")
            continue

        # 4. 使用 PyTorch 计算预期结果
        expected_output = conv2d_torch(input_image, kernel, stride=stride, padding=padding)

        # 5. 验证比对
        if cuda_output.shape != expected_output.shape:
            print(f"FAIL: Shape mismatch!")
            print(f"  CUDA: {cuda_output.shape}, Expected: {expected_output.shape}")
        elif np.allclose(cuda_output, expected_output, atol=1e-5):
            print(f"PASS: Logic is correct.")
        else:
            print(f"FAIL: Value mismatch.")
            print(f"  Max difference: {np.max(np.abs(cuda_output - expected_output))}")

        # 可选：运行完清理掉，防止干扰下一次
        if os.path.exists('outputs.txt'):
            os.remove('outputs.txt')
        if os.path.exists('outputs.bin'):
            os.remove('outputs.bin')

if __name__ == "__main__":
    main()