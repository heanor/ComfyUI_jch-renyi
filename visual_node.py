import torch

class SmartVisualizer:
	@classmethod
	def INPUT_TYPES(s):
		return {"required": {"data": ("*",)}}

	RETURN_TYPES = ("STRING",)
	FUNCTION = "process_data"
	CATEGORY = "VisualHelper"
	OUTPUT_NODE = True 

	def process_data(self, data):
		# 【关键】设置 torch 的打印选项，控制折叠显示的范围
		torch.set_printoptions(threshold=100, edgeitems=3, precision=4, linewidth=80)
		
		def format_recursive(item, depth=0):
			indent = "  " * depth
			
			def get_icon(key):
				k = str(key).lower()
				# 保持 V9 确定的优先级：reference 优先
				if 'reference' in k: return "🖼️"
				if 'mask' in k: return "🎭"
				if 'latent' in k: return "💠"
				if 'pooled' in k: return "⚙️"
				return "🔹"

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
					icon = get_icon(k)
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  {icon} '{k}': {format_recursive(v, depth + 1)}{comma}")
				lines.append(indent + "}")
				return "\n".join(lines)
			
			elif isinstance(item, (list, tuple)):
				bracket = ["[", "]"] if isinstance(item, list) else ("(", ")")
				if not item: return f"{bracket[0]}{bracket[1]}"
				lines = [bracket[0]]
				for i, v in enumerate(item):
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  📜 {format_recursive(v, depth + 1)}{comma}")
				lines.append(indent + bracket[1])
				return "\n".join(lines)
			
			elif item is None:
				return "None"
			
			return str(item)

		# V8-V10 核心：全频段递归猎犬逻辑（保持不变）
		def recursive_shape_hunter(item, current_key=""):
			found = []
			k_lower = str(current_key).lower()
			is_target = any(term in k_lower for term in ['reference', 'mask', 'concat', 'latent'])

			if isinstance(item, torch.Tensor):
				if is_target:
					found.append((current_key, list(item.shape)))
				return found
			
			if isinstance(item, dict) and "samples" in item and isinstance(item["samples"], torch.Tensor):
				if is_target:
					found.append((current_key, list(item["samples"].shape)))
				return found

			if isinstance(item, dict):
				for k, v in item.items():
					found.extend(recursive_shape_hunter(v, k))
			elif isinstance(item, (list, tuple)):
				for i, v in enumerate(item):
					new_key = f"{current_key}[{i}]" if current_key else f"[{i}]"
					found.extend(recursive_shape_hunter(v, new_key))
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
				for k, shape in hunted_shapes:
					if (k, str(shape)) in seen: continue
					seen.add((k, str(shape)))
					k_lower = str(k).lower()
					icon = "🔹"
					if 'reference' in k_lower: icon = "🖼️"
					elif 'mask' in k_lower: icon = "🎭"
					elif 'latent' in k_lower or 'concat' in k_lower: icon = "💠"
					info_str += f"├─ {icon} {k}: {shape}\n"
				
				last_idx = info_str.rfind("├─")
				if last_idx != -1:
					info_str = info_str[:last_idx] + "└─" + info_str[last_idx+2:]
			else:
				info_str += "\n🔍 [全频段附加矩阵扫描]\n└─ ⚠️ 未探测到特征矩阵。\n"

			return info_str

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