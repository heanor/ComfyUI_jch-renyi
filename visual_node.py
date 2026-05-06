import torch
import contextlib

class SmartVisualizer:
	@classmethod
	def INPUT_TYPES(s):
		return {"required": {"data": ("*",)}}

	RETURN_TYPES = ("STRING",)
	FUNCTION = "process_data"
	CATEGORY = "VisualHelper"
	OUTPUT_NODE = True 
	DESCRIPTION = "通用数据探针：可视化任意类型数据的结构、Shape 和数值内容"

	@staticmethod
	def _get_icon(key):
		k = str(key).lower()
		# 保持 V9 确定的优先级：reference 优先
		if 'reference' in k: return "🖼️"
		if 'mask' in k: return "🎭"
		if 'latent' in k: return "💠"
		if 'pooled' in k: return "⚙️"
		return "🔹"

	@staticmethod
	@contextlib.contextmanager
	def _temporary_printoptions(**kwargs):
		"""临时修改 torch 打印选项，退出时自动恢复，避免全局污染"""
		old_threshold = torch._tensor_str.PRINT_OPTS.threshold
		old_edgeitems = torch._tensor_str.PRINT_OPTS.edgeitems
		old_precision = torch._tensor_str.PRINT_OPTS.precision
		old_linewidth = torch._tensor_str.PRINT_OPTS.linewidth
		torch.set_printoptions(**kwargs)
		try:
			yield
		finally:
			torch.set_printoptions(
				threshold=old_threshold,
				edgeitems=old_edgeitems,
				precision=old_precision,
				linewidth=old_linewidth,
			)

	def process_data(self, data):

		def format_recursive(item, depth=0, max_depth=20):
			"""递归格式化任意数据结构，带深度保护"""
			if depth > max_depth:
				return f"⚠️ [数据嵌套超过 {max_depth} 层，已截断]"

			indent = "  " * depth

			if isinstance(item, torch.Tensor):
				# 获取张量的物理属性
				shape_list = list(item.shape)
				# V10 新增：精准提取行数（序列长度），通常为第 2 维
				rows = shape_list[1] if len(shape_list) >= 2 else (shape_list[0] if len(shape_list) > 0 else 0)
				
				raw_str = str(item)
				indented_raw = raw_str.replace('\n', '\n' + indent + "    ")
				
				# V10 强化：在 tensor 标签旁直接注入行数信息，实现一眼看穿折叠数据
				return f"🔢 **tensor** [行数: {rows} | Shape: {shape_list}]\n{indent}    {indented_raw}"
			
			elif isinstance(item, dict):
				lines = ["{"]
				for i, (k, v) in enumerate(item.items()):
					icon = self._get_icon(k)
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  {icon} '{k}': {format_recursive(v, depth + 1, max_depth)}{comma}")
				lines.append(indent + "}")
				return "\n".join(lines)
			
			elif isinstance(item, (list, tuple)):
				bracket = ["[", "]"] if isinstance(item, list) else ("(", ")")
				if not item: return f"{bracket[0]}{bracket[1]}"
				lines = [bracket[0]]
				for i, v in enumerate(item):
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  📜 {format_recursive(v, depth + 1, max_depth)}{comma}")
				lines.append(indent + bracket[1])
				return "\n".join(lines)
			
			elif item is None:
				return "None"
			
			return str(item)

		# V8-V10 核心：全频段递归猎犬逻辑（修复版）
		def recursive_shape_hunter(item, current_key="", depth=0, max_depth=20):
			"""递归搜索关键 tensor 的 shape，带深度保护"""
			if depth > max_depth:
				return []

			found = []
			k_lower = str(current_key).lower()
			is_target = any(term in k_lower for term in ['reference', 'mask', 'concat', 'latent'])

			# 修复：根层级（current_key 为空）传入的 tensor 也应记录
			is_root = (current_key == "" and depth == 0)

			if isinstance(item, torch.Tensor):
				if is_target or is_root:
					label = current_key if current_key else "input_tensor"
					found.append((label, list(item.shape)))
				return found
			
			# 修复：处理含 samples 的 dict 后不再提前 return，继续遍历其他 key
			if isinstance(item, dict):
				if "samples" in item and isinstance(item.get("samples"), torch.Tensor):
					if is_target or is_root:
						label = current_key if current_key else "input_latent"
						found.append((label, list(item["samples"].shape)))
				for k, v in item.items():
					# 已经处理过 samples 的情况下跳过它，避免重复
					if k == "samples" and isinstance(v, torch.Tensor) and (is_target or is_root):
						continue
					found.extend(recursive_shape_hunter(v, k, depth + 1, max_depth))
			elif isinstance(item, (list, tuple)):
				for i, v in enumerate(item):
					new_key = f"{current_key}[{i}]" if current_key else f"[{i}]"
					found.extend(recursive_shape_hunter(v, new_key, depth + 1, max_depth))
			return found

		def extract_sequence_info(any_data):
			info_str = ""
			if isinstance(any_data, list) and len(any_data) > 0 and isinstance(any_data[0], list) and len(any_data[0]) >= 1:
				tensor_data = any_data[0][0]
				if isinstance(tensor_data, torch.Tensor):
					shape = tensor_data.shape
					info_str += f"📊 [条件信号主轴探测]\n"
					info_str += f"├─ 文本/语义矩阵: {list(shape)}\n"
					if len(shape) >= 2:
						info_str += f"└─ 核心序列长度: {shape[1]} Tokens\n"
			
			hunted_shapes = recursive_shape_hunter(any_data)
			if hunted_shapes:
				info_str += "\n🔍 [全频段附加矩阵扫描]\n"
				seen = set() 
				scan_lines = []
				for k, shape in hunted_shapes:
					if (k, str(shape)) in seen: continue
					seen.add((k, str(shape)))
					k_lower = str(k).lower()
					icon = self._get_icon(k)
					scan_lines.append(f"├─ {icon} {k}: {shape}\n")
				
				# 修复：将最后一个 ├─ 替换为 └─，仅在 scan_lines 范围内操作
				if scan_lines:
					scan_lines[-1] = scan_lines[-1].replace("├─", "└─", 1)
				info_str += "".join(scan_lines)
			else:
				info_str += "\n🔍 [全频段附加矩阵扫描]\n└─ ⚠️ 未探测到特征矩阵。\n"

			return info_str

		# 【关键修复】使用上下文管理器，执行完后自动恢复全局打印选项
		with self._temporary_printoptions(threshold=100, edgeitems=3, precision=4, linewidth=80):
			# 执行探测
			seq_info = extract_sequence_info(data)
			raw_data_text = format_recursive(data)

		# 组装 UI 界面
		final_text = "====================================\n"
		final_text += "      JCH 深度探针：物理架构分析 v10   \n"
		final_text += "====================================\n"
		final_text += seq_info + "\n"
		final_text += "------------------------------------\n"
		final_text += "📂 **Raw Data Structure**\n"
		final_text += raw_data_text

		return {"ui": {"text": [final_text]}, "result": (final_text,)}

NODE_CLASS_MAPPINGS = {"SmartVisualizer": SmartVisualizer}
NODE_DISPLAY_NAME_MAPPINGS = {"SmartVisualizer": "🔍 JCH 显示任意 v10"}