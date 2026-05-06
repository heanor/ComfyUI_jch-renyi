import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

app.registerExtension({
	name: "Visualizer.SmartDisplay.UI",
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name === "SmartVisualizer") {
			
			const onNodeCreated = nodeType.prototype.onNodeCreated;
			nodeType.prototype.onNodeCreated = function() {
				const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
				
				// 仿照 JCH 案例：初始化时创建 widget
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
					widget.value = "等待数据输入...";
				}
				
				this.setSize([400, 250]);
				return r;
			};

			const onExecuted = nodeType.prototype.onExecuted;
			nodeType.prototype.onExecuted = function(message) {
				onExecuted?.apply(this, arguments);

				if (message && message.text) {
					let widget = this.widgets && this.widgets.find(w => w.name === "display_text");
					if (widget) {
						widget.value = message.text.join("");
						// 修复：只允许节点变大，不缩小用户手动调整过的尺寸
						const minSize = this.computeSize();
						const curSize = this.size;
						const finalW = Math.max(curSize[0], minSize[0]);
						const finalH = Math.max(curSize[1], minSize[1]);
						this.setSize([finalW, finalH]);
						this.setDirtyCanvas(true, true);
						// 自动滚动到顶部，方便查看
						widget.inputEl.scrollTop = 0;
					}
				}
			};
		}
	}
});