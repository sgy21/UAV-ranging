import heapq
import struct
import os


class HuffmanNode:
    """哈夫曼树节点"""
    def __init__(self, byte=None, freq=0, left=None, right=None):
        self.byte = byte      # 字节值 (0~255)，仅叶子节点有效
        self.freq = freq      # 频率
        self.left = left      # 左子节点
        self.right = right    # 右子节点

    def __lt__(self, other):
        # 用于最小堆比较，频率小的优先级高
        return self.freq < other.freq


def build_freq_table(data):
    """统计字节频率，返回长度为256的列表"""
    freq = [0] * 256
    for b in data:
        freq[b] += 1
    return freq


def build_huffman_tree(freq):
    """根据频率表构建哈夫曼树，返回根节点"""
    heap = []
    # 为每个出现过的字节创建叶子节点
    for byte in range(256):
        if freq[byte] > 0:
            node = HuffmanNode(byte=byte, freq=freq[byte])
            heapq.heappush(heap, node)

    # 如果文件为空或只有一种字节的特殊处理
    if len(heap) == 0:
        return None
    if len(heap) == 1:
        # 只有一个节点时，手动创建一个父节点，确保编码可以进行
        node = heapq.heappop(heap)
        parent = HuffmanNode(freq=node.freq, left=node)
        heapq.heappush(heap, parent)

    # 不断合并频率最小的两个节点
    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(freq=left.freq + right.freq,
                             left=left, right=right)
        heapq.heappush(heap, merged)

    return heap[0]  # 根节点


def generate_codes(root):
    """遍历哈夫曼树生成编码表，返回长度为256的字符串列表"""
    codes = [''] * 256

    def _traverse(node, code):
        if node is None:
            return
        # 叶子节点
        if node.left is None and node.right is None:
            codes[node.byte] = code
            return
        # 非叶子，左0右1
        _traverse(node.left, code + '0')
        _traverse(node.right, code + '1')

    _traverse(root, '')
    return codes


def compress(input_path, output_path):
    """
    压缩文件
    :param input_path: 原始文件路径
    :param output_path: 压缩后文件路径
    """
    # 1. 读取原文件所有字节
    with open(input_path, 'rb') as f:
        data = f.read()

    if not data:
        # 空文件直接创建空压缩文件（或按约定写入频率全0）
        with open(output_path, 'wb') as f_out:
            f_out.write(struct.pack('256I', *([0]*256)))
            f_out.write(struct.pack('I', 0))  # 填充位数
        return

    # 2. 统计频率
    freq = build_freq_table(data)

    # 3. 构建哈夫曼树
    root = build_huffman_tree(freq)

    # 4. 生成编码表
    codes = generate_codes(root)

    # 5. 写入头部信息（频率表 + 填充位数占位符）
    with open(output_path, 'wb') as f_out:
        # 写入256个频率（每个4字节无符号整数）
        f_out.write(struct.pack('256I', *freq))

        # 6. 生成整个二进制编码字符串
        encoded_bits = ''.join(codes[b] for b in data)

        # 计算填充位数（为了按字节写入）
        pad_len = (8 - len(encoded_bits) % 8) % 8
        encoded_bits += '0' * pad_len

        # 写入填充位数（4字节）
        f_out.write(struct.pack('I', pad_len))

        # 将二进制串转换为字节流并写入
        for i in range(0, len(encoded_bits), 8):
            byte_chunk = encoded_bits[i:i+8]
            f_out.write(bytes([int(byte_chunk, 2)]))

    original_size = len(data)
    compressed_size = os.path.getsize(output_path)
    print(f'压缩完成: {input_path} -> {output_path}')
    print(f'原始大小: {original_size} 字节')
    print(f'压缩后大小: {compressed_size} 字节')
    if original_size > 0:
        print(f'压缩比: {compressed_size / original_size:.4f}')


def decompress(input_path, output_path):
    """
    解压文件
    :param input_path: 压缩文件路径
    :param output_path: 解压后文件路径
    """
    with open(input_path, 'rb') as f_in:
        # 1. 读取频率表
        freq_data = f_in.read(256 * 4)
        if len(freq_data) < 256 * 4:
            raise ValueError("文件格式错误")
        freq = list(struct.unpack('256I', freq_data))

        # 2. 读取填充位数
        pad_len_data = f_in.read(4)
        if len(pad_len_data) < 4:
            raise ValueError("文件格式错误")
        pad_len = struct.unpack('I', pad_len_data)[0]

        # 3. 读取压缩后的数据
        compressed_data = f_in.read()

    # 4. 重建哈夫曼树
    root = build_huffman_tree(freq)
    if root is None:
        # 空文件
        with open(output_path, 'wb') as f_out:
            pass
        return

    # 5. 将压缩字节转换为二进制字符串
    bit_string = ''.join(f'{byte:08b}' for byte in compressed_data)
    # 移除填充位
    if pad_len > 0:
        bit_string = bit_string[:-pad_len]

    # 6. 解码
    decoded_bytes = []
    node = root
    for bit in bit_string:
        if bit == '0':
            node = node.left
        else:
            node = node.right
        # 到达叶子节点
        if node.left is None and node.right is None:
            decoded_bytes.append(node.byte)
            node = root

    # 7. 写入解压文件
    with open(output_path, 'wb') as f_out:
        f_out.write(bytes(decoded_bytes))

    print(f'解压完成: {input_path} -> {output_path}')


# 测试用例
if __name__ == '__main__':
    # 简单自测试：对一个文本文件进行压缩解压，验证正确性
    test_input = 'test_input.txt'
    test_compressed = 'test_compressed.huff'
    test_output = 'test_output.txt'

    # 生成一个测试文件
    with open(test_input, 'w', encoding='utf-8') as f:
        f.write("this is an example for huffman encoding test.\n" * 1000)

    compress(test_input, test_compressed)
    decompress(test_compressed, test_output)

    # 验证
    with open(test_input, 'rb') as f1, open(test_output, 'rb') as f2:
        if f1.read() == f2.read():
            print("验证通过：解压文件与原始文件完全一致！")
        else:
            print("验证失败：文件不一致！")