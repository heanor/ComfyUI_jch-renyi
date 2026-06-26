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
	DESCRIPTION = "通用数据探针 v11.3：智能管道识别版。动态识别 Token数/通道数/像素高，完美解决多管道命名混淆问题。"

	@staticmethod
	def _get_icon(key):
		k = str(key).lower()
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

		# 已知"重型/不可视化"对象类型黑名单，避免误展开导致卡死
		_HEAVY_TYPE_NAMES = {
			"ModelPatcher", "CLIP", "VAE", "ControlNet",
			"torch.nn.Module", "Module",
			"AutoencoderKL", "SD", "SDXL", "Flux",
			"FolderPaths", "FolderNames",
		}

		def _safe_repr(obj, max_len=200):
			"""安全 repr，捕获异常并截断"""
			try:
				s = repr(obj)
			except Exception as e:
				return f"<repr 失败: {type(e).__name__}: {e}>"
			if len(s) > max_len:
				return s[:max_len] + f"... (+{len(s) - max_len} chars)"
			return s

		def format_recursive(item, depth=0, max_depth=20):
			"""递归格式化任意数据结构，带深度保护"""
			if depth > max_depth:
				return f"⚠️ [数据嵌套超过 {max_depth} 层，已截断]"

			indent = "  " * depth

			if item is None:
				return "None"

			# torch.Tensor：动态管道语义识别
			if isinstance(item, torch.Tensor):
				shape_list = list(item.shape)
				dims = len(shape_list)
				
				# 默认命名定义
				dim1_name = "行数"
				dim1_value = shape_list[1] if dims >= 2 else (shape_list[0] if dims > 0 else 0)
				pipe_tag = "未知矩阵"

				# 【智能语义流判定逻辑】
				if dims == 3:
					# 结构如 [1, 77, 768] 或 [1, 25, 2560] -> 文本条件信号流
					dim1_name = "Token数量"
					pipe_tag = "文本条件 (Conditioning)"
				elif dims == 4:
					# 判定是图像流还是潜空间流
					if shape_list[-1] in [1, 3, 4] and shape_list[1] > 16:
						# 结构如 [1, 512, 512, 3] -> 最后一维是标准通道，第二维是高度
						dim1_name = "图像高度(Height)"
						pipe_tag = "标准图像 (Image)"
					elif shape_list[1] in [4, 16]:
						# 结构如 [1, 4, 64, 64] 或 [1, 16, 64, 64] -> 第二维是Latent通道
						dim1_name = "特征通道数(Channels)"
						pipe_tag = "潜空间 (Latent)"
					else:
						# 其他四维张量兜底
						dim1_name = "第2维长度"
						pipe_tag = "4D张量"

				dtype_str = str(item.dtype).replace("torch.", "")
				device_str = str(item.device)
				
				stats_str = ""
				if item.numel() > 0 and (item.is_floating_point() or "int" in dtype_str):
					try:
						stats_str = f" | min: {item.min().item():.4f} | max: {item.max().item():.4f} | mean: {item.float().mean().item():.4f}"
					except Exception:
						pass

				raw_str = str(item)
				indented_raw = raw_str.replace('\n', '\n' + indent + "    ")

				return f"🔢 **tensor ({pipe_tag})** [{dim1_name}: {dim1_value} | Shape: {shape_list} | dtype: {dtype_str} | device: {device_str}{stats_str}]\n{indent}    {indented_raw}"

			# numpy.ndarray
			try:
				import numpy as _np
				if isinstance(item, _np.ndarray):
					shape_list = list(item.shape)
					dtype_str = str(item.dtype)
					size = item.size
					stats_str = ""
					try:
						if size > 0 and ("float" in dtype_str or "int" in dtype_str):
							stats_str = f" | min: {item.min():.4f} | max: {item.max():.4f} | mean: {item.mean():.4f}"
					except Exception:
						pass
					raw_str = _np.array2string(item, threshold=50, edgeitems=2, max_line_width=80, suppress_small=True)
					indented_raw = raw_str.replace('\n', '\n' + indent + "    ")
					return f"🔢 **ndarray** [Shape: {shape_list} | dtype: {dtype_str} | size: {size}{stats_str}]\n{indent}    {indented_raw}"
			except ImportError:
				pass

			# PIL.Image
			try:
				from PIL import Image as _PILImage
				if isinstance(item, _PILImage.Image):
					w, h = item.size
					mode = item.mode
					info_keys = list(item.info.keys()) if item.info else []
					return f"🖼️ **PIL.Image** [size(WxH): {w}x{h} | mode: {mode} | info_keys: {info_keys}]"
			except ImportError:
				pass

			# bytes / bytearray
			if isinstance(item, (bytes, bytearray)):
				preview = bytes(item[:64])
				try:
					text = preview.decode('utf-8')
					preview_str = f"utf8: {text!r}"
				except UnicodeDecodeError:
					preview_str = f"hex: {preview.hex()}"
				suffix = "..." if len(item) > 64 else ""
				return f"📦 **{type(item).__name__}** [len: {len(item)} | {preview_str}{suffix}]"

			# dict
			if isinstance(item, dict):
				lines = ["{"]
				for i, (k, v) in enumerate(item.items()):
					icon = self._get_icon(k)
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  {icon} '{k}': {format_recursive(v, depth + 1, max_depth)}{comma}")
				lines.append(indent + "}")
				return "\n".join(lines)

			# list / tuple
			if isinstance(item, (list, tuple)):
				bracket = ["[", "]"] if isinstance(item, list) else ("(", ")")
				if not item: return f"{bracket[0]}{bracket[1]}"
				lines = [bracket[0]]
				for i, v in enumerate(item):
					comma = "," if i < len(item) - 1 else ""
					lines.append(f"{indent}  📜 [{i}] {format_recursive(v, depth + 1, max_depth)}{comma}")
				lines.append(indent + bracket[1])
				return "\n".join(lines)

			# 基本类型
			if isinstance(item, (int, float, str, bool)):
				if isinstance(item, str) and len(item) > 300:
					return f"'{item[:300]}... (+{len(item) - 300} chars)'"
				return repr(item) if isinstance(item, str) else str(item)

			# 自定义对象
			class_name = type(item).__name__
			module_name = type(item).__module__ or "builtins"

			if class_name in _HEAVY_TYPE_NAMES or "ModelPatcher" in class_name:
				return f"⚙️ **<{module_name}.{class_name}>** [模型/重型对象，跳过内部展开]\n{indent}    {_safe_repr(item, 150)}"

			if hasattr(item, '__dict__'):
				try:
					attrs = vars(item)
					if attrs:
						lines = [f"🏷️ **<{module_name}.{class_name}>** {{"]
						attr_items = list(attrs.items())
						for i, (k, v) in enumerate(attr_items):
							comma = "," if i < len(attr_items) - 1 else ""
							if k.startswith('_'):
								v_type = type(v).__name__
								lines.append(f"{indent}  🔒 '{k}': <{v_type}>{comma}")
							else:
								v_type = type(v).__name__
								if isinstance(v, torch.Tensor):
									lines.append(f"{indent}  🔹 '{k}': <{v_type} shape={list(v.shape)}>{comma}")
								elif isinstance(v, (int, float, str, bool, type(None))):
									lines.append(f"{indent}  🔹 '{k}': {repr(v) if isinstance(v, str) else v} ({v_type}){comma}")
								else:
									lines.append(f"{indent}  🔹 '{k}': <{v_type}> {_safe_repr(v, 80)}{comma}")
						lines.append(indent + "}")
						return "\n".join(lines)
					else:
						return f"🏷️ **<{module_name}.{class_name}>** (无 __dict__ 属性)"
				except Exception as e:
					return f"🏷️ **<{module_name}.{class_name}>** [展开失败: {e}]\n{indent}    {_safe_repr(item, 150)}"

			return _safe_repr(item, 200)

		def recursive_shape_hunter(item, current_key="", depth=0, max_depth=20):
			"""递归搜索关键 tensor 的 shape，带深度保护"""
			if depth > max_depth:
				return []

			found = []
			k_lower = str(current_key).lower()
			is_target = any(term in k_lower for term in ['reference', 'mask', 'concat', 'latent'])
			is_root = (current_key == "" and depth == 0)

			if isinstance(item, torch.Tensor):
				if is_target or is_root:
					label = current_key if current_key else "input_tensor"
					found.append((label, list(item.shape)))
				return found
			
			if isinstance(item, dict):
				if "samples" in item and isinstance(item.get("samples"), torch.Tensor):
					if is_target or is_root:
						label = current_key if current_key else "input_latent"
						found.append((label, list(item["samples"].shape)))
				for k, v in item.items():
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
			
			# 1. 尝试探测 CONDITIONING (文本/语义矩阵)
			if isinstance(any_data, list) and len(any_data) > 0 and isinstance(any_data[0], list) and len(any_data[0]) >= 1:
				tensor_data = any_data[0][0]
				if isinstance(tensor_data, torch.Tensor):
					shape = tensor_data.shape
					info_str += f"📊 [条件信号主轴探测]\n"
					info_str += f"├─ 文本/语义矩阵: {list(shape)}\n"
					if len(shape) >= 2:
						info_str += f"└─ 核心序列长度: {shape[1]} Tokens\n"
			
			# 2. 直接探测 IMAGE 图像流 (通常为张量: [B, H, W, C])
			elif isinstance(any_data, torch.Tensor) and len(any_data.shape) == 4 and any_data.shape[-1] in [1, 3, 4]:
				shape = list(any_data.shape)
				info_str += f"🖼️ [标准图像主轴探测]\n"
				info_str += f"├─ 图像批次矩阵: {shape} [Batch, Height, Width, Channel]\n"
				info_str += f"├─ 物理分辨率: {shape[2]} x {shape[1]} (宽x高)\n"
				info_str += f"└─ 像素通道数: {shape[3]} ({'RGB 彩色' if shape[3]==3 else 'RGBA 带透明度' if shape[3]==4 else '单通道/遮罩'})\n"

			# 3. 直接探测 LATENT 隐空间字典 (格式通常为 {"samples": tensor})
			elif isinstance(any_data, dict) and "samples" in any_data and isinstance(any_data["samples"], torch.Tensor):
				latent_tensor = any_data["samples"]
				shape = list(latent_tensor.shape) 
				info_str += f"💠 [潜空间矩阵主轴探测]\n"
				info_str += f"├─ 潜空间核心矩阵: {shape} [Batch, Channel, Height, Width]\n"
				if len(shape) == 4:
					info_str += f"├─ 潜空间特征尺寸: {shape[3]} x {shape[2]} (宽x高)\n"
					info_str += f"├─ 潜空间特征通道: {shape[1]} (特征压缩维)\n"
					info_str += f"└─ 对应还原物理尺寸: {shape[3]*8} x {shape[2]*8} (估算 VAE 8x 还原分辨率)\n"

			# 4. 全频段猎犬扫描
			hunted_shapes = recursive_shape_hunter(any_data)
			if hunted_shapes:
				info_str += "\n🔍 [全频段附加矩阵扫描]\n"
				seen = set() 
				scan_lines = []
				for k, shape in hunted_shapes:
					if (k, str(shape)) in seen: continue
					seen.add((k, str(shape)))
					icon = self._get_icon(k)
					scan_lines.append(f"├─ {icon} {k}: {shape}\n")
				
				if scan_lines:
					scan_lines[-1] = scan_lines[-1].replace("├─", "└─", 1)
				info_str += "".join(scan_lines)
			else:
				if not info_str:
					info_str += "\n🔍 [全频段附加矩阵扫描]\n└─ ⚠️ 未探测到特征矩阵。\n"

			return info_str

		with self._temporary_printoptions(threshold=100, edgeitems=3, precision=4, linewidth=80):
			seq_info = extract_sequence_info(data)
			raw_data_text = format_recursive(data)

		# 组装 UI 界面
		final_text = "====================================\n"
		final_text += "      JCH 深度探针：物理架构分析 v11.3  \n"
		final_text += "====================================\n"
		final_text += seq_info + "\n"
		final_text += "------------------------------------\n"
		final_text += "📂 **Raw Data Structure**\n"
		final_text += raw_data_text

		return {"ui": {"text": [final_text]}, "result": (final_text,)}

NODE_CLASS_MAPPINGS = {"SmartVisualizer": SmartVisualizer}
NODE_DISPLAY_NAME_MAPPINGS = {"SmartVisualizer": "🔍 JCH 显示任意 v11.3"}