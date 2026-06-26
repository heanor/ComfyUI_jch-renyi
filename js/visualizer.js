import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// 说明文档：在节点内可直接查看
const HELP_TEXT = `====================================
   JCH 深度探针 v11 - 使用说明
====================================

【一、节点功能】
本节点是通用数据探针，可接入任意节点
输出，可视化查看数据的结构、Shape、
数值范围、类型等信息，用于学习 ComfyUI
各节点的数据流向。

【二、显示字段含义】

🔢 Tensor / ndarray
 ├─ Shape      张量形状（最关键）
 ├─ dtype      数据类型
 │             float32 / bfloat16 / uint8
 ├─ device     所在设备 cpu / cuda:0
 ├─ 行数       第2维大小（序列长度）
 ├─ min/max/mean  数值范围
 └─ 数值预览   前几行内容

🖼️ PIL.Image
 ├─ size(WxH)  宽高
 ├─ mode       RGB / RGBA / L
 └─ info_keys  元数据键

📦 bytes
 ├─ len        字节长度
 └─ 预览       utf-8 文本 / hex

🏷️ 自定义对象
 ├─ 类名       <module.ClassName>
 ├─ 黑名单对象 模型/VAE 等只显示类名
 └─ 普通对象   展开 __dict__ 顶层属性

【三、Shape 在 ComfyUI 的语义】

IMAGE          [B, H, W, 3]
               批次/高/宽/RGB
               值域 0.0~1.0

LATENT (SD1.5) [B, 4, H/8, W/8]
LATENT (SDXL)  [B, 16, H/8, W/8]
               潜空间表示
               值域通常 -5~5

CONDITIONING   [[tensor, {pooled}]]
               tensor: [1, 77, 768]
               77 = CLIP 最大 token 数
               768 = 嵌入维度(SD1.5)

MASK           [B, H, W] 或 [H, W]
               值域 0.0~1.0

【四、值域参考】

IMAGE 像素     0.0 ~ 1.0 (归一化)
LATENT         -5 ~ 5, mean≈0
CONDITIONING   -10 ~ 10, 稀疏
MASK           0.0 ~ 1.0

【五、推荐接入位置】

1. Load Checkpoint
   → 看三类模型对象
2. CLIP Text Encode
   → 看 CONDITIONING 结构
3. Empty Latent Image
   → 看初始 LATENT shape
4. KSampler
   → 看去噪后 LATENT
5. VAE Decode
   → 看 LATENT 变 IMAGE
6. SaveImage 之前
   → 看最终 IMAGE

【六、图标说明】

🔢  Tensor / ndarray
🖼️  PIL.Image
📦  bytes
🎭  mask 字段
💠  latent 字段
⚙️  pooled 字段 / 模型对象
🏷️  自定义对象
📜  list / tuple 元素
🔹  普通字段
🔒  私有属性

【七、注意事项】

• 模型对象(ModelPatcher/CLIP/
  VAE 等)只显示类名，不展开内部
  以防卡死
• 长字符串自动截断到 300 字符
• 嵌套超过 20 层会截断
• repr 失败不会让节点崩溃

【八、按钮使用】

📊 查看数据  → 显示节点输出
📖 查看说明  → 显示本文档
执行后默认显示数据
====================================
`;

app.registerExtension({
	name: "Visualizer.SmartDisplay.UI",
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name === "SmartVisualizer") {

			const onNodeCreated = nodeType.prototype.onNodeCreated;
			nodeType.prototype.onNodeCreated = function() {
				const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

				// 创建数据展示 widget
				if (!this.widgets || !this.widgets.find(w => w.name === "display_text")) {
					const widget = ComfyWidgets["STRING"](
						this,
						"display_text",
						["STRING", { multiline: true }],
						app
					).widget;

					widget.inputEl.readOnly = true;
					widget.inputEl.style.backgroundColor = "#1a1a1a";
					widget.inputEl.style.color = "#8ac08e";
					widget.inputEl.style.fontFamily = "monospace";
					widget.inputEl.style.fontSize = "12px";
					// 初始显示说明文档
					widget.value = HELP_TEXT;
					// 缓存原始数据，便于切换
					this._dataValue = null;
					this._viewMode = "help"; // help | data
				}

				// 添加切换按钮
				if (!this.widgets || !this.widgets.find(w => w.name === "toggle_view")) {
					const btn = this.addWidget(
						"button",
						"toggle_view",
						"📖 查看说明",
						() => {
							const textWidget = this.widgets && this.widgets.find(w => w.name === "display_text");
							if (!textWidget) return;

							if (this._viewMode === "help") {
								// 切到数据
								if (this._dataValue) {
									textWidget.value = this._dataValue;
									this._viewMode = "data";
									btn.name = "📖 查看说明";
								} else {
									textWidget.value = "⚠️ 暂无数据，请先执行工作流\\n\\n点击 [📖 查看说明] 返回说明文档";
								}
							} else {
								// 切到说明
								textWidget.value = HELP_TEXT;
								this._viewMode = "help";
								btn.name = "📊 查看数据";
							}
							textWidget.inputEl.scrollTop = 0;
							this.setDirtyCanvas(true, true);
						}
					);
					// 初始按钮文案（因 widget 默认会复用 value 字段）
					btn.name = "📊 查看数据";
				}

				this.setSize([400, 350]);
				return r;
			};

			const onExecuted = nodeType.prototype.onExecuted;
			nodeType.prototype.onExecuted = function(message) {
				onExecuted?.apply(this, arguments);

				if (message && message.text) {
					const dataText = message.text.join("");
					// 缓存数据
					this._dataValue = dataText;

					let widget = this.widgets && this.widgets.find(w => w.name === "display_text");
					if (widget) {
						// 执行后默认切到数据视图
						widget.value = dataText;
						this._viewMode = "data";

						// 同步更新按钮文案
						const btn = this.widgets && this.widgets.find(w => w.name === "toggle_view");
						if (btn) btn.name = "📖 查看说明";

						const minSize = this.computeSize();
						const curSize = this.size;
						const finalW = Math.max(curSize[0], minSize[0]);
						const finalH = Math.max(curSize[1], minSize[1]);
						this.setSize([finalW, finalH]);
						this.setDirtyCanvas(true, true);
						widget.inputEl.scrollTop = 0;
					}
				}
			};
		}
	}
});
