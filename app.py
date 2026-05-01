import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import time
from db import DatabaseManager

# 设置页面配置
st.set_page_config(
    page_title="ML Animation Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 初始化数据库
db = DatabaseManager()

# 初始化会话状态
if 'layers' not in st.session_state:
    st.session_state.layers = []
if 'input_shape' not in st.session_state:
    st.session_state.input_shape = {'type': 'Dense', 'units': 784}
if 'current_config_name' not in st.session_state:
    st.session_state.current_config_name = ""
if 'animation_running' not in st.session_state:
    st.session_state.animation_running = False
if 'highlighted_layer' not in st.session_state:
    st.session_state.highlighted_layer = -1

# 主标题
st.title("🧠 ML Animation Studio")
st.markdown("可视化构建神经网络，实时预览网络结构，播放前向传播动画")

# 侧边栏布局
st.sidebar.header("📝 网络配置")

# 输入层配置
st.sidebar.subheader("输入层")
input_type = st.sidebar.selectbox(
    "输入类型",
    ["Dense", "Conv2D"],
    key="input_type"
)

if input_type == "Dense":
    input_units = st.sidebar.number_input(
        "输入单元数",
        min_value=1,
        max_value=10000,
        value=784,
        key="input_units"
    )
    st.session_state.input_shape = {'type': 'Dense', 'units': input_units}
else:
    input_channels = st.sidebar.number_input(
        "通道数",
        min_value=1,
        max_value=256,
        value=3,
        key="input_channels"
    )
    input_height = st.sidebar.number_input(
        "高度",
        min_value=1,
        max_value=1024,
        value=28,
        key="input_height"
    )
    input_width = st.sidebar.number_input(
        "宽度",
        min_value=1,
        max_value=1024,
        value=28,
        key="input_width"
    )
    st.session_state.input_shape = {
        'type': 'Conv2D',
        'channels': input_channels,
        'height': input_height,
        'width': input_width
    }

# 添加层
st.sidebar.subheader("添加层")
layer_type = st.sidebar.selectbox(
    "层类型",
    ["Dense", "Conv2D", "MaxPooling2D", "Dropout", "Flatten"],
    key="add_layer_type"
)

if layer_type == "Dense":
    dense_units = st.sidebar.number_input(
        "单元数",
        min_value=1,
        max_value=10000,
        value=256,
        key="dense_units"
    )
    dense_activation = st.sidebar.selectbox(
        "激活函数",
        ["relu", "sigmoid", "tanh", "softmax", "linear"],
        key="dense_activation"
    )
    
    if st.sidebar.button("添加全连接层", key="add_dense"):
        st.session_state.layers.append({
            'type': 'Dense',
            'units': dense_units,
            'activation': dense_activation
        })
        st.rerun()

elif layer_type == "Conv2D":
    conv_filters = st.sidebar.number_input(
        "卷积核数量",
        min_value=1,
        max_value=1024,
        value=32,
        key="conv_filters"
    )
    conv_kernel = st.sidebar.number_input(
        "卷积核大小",
        min_value=1,
        max_value=31,
        value=3,
        key="conv_kernel"
    )
    conv_strides = st.sidebar.number_input(
        "步长",
        min_value=1,
        max_value=10,
        value=1,
        key="conv_strides"
    )
    conv_activation = st.sidebar.selectbox(
        "激活函数",
        ["relu", "sigmoid", "tanh", "linear"],
        key="conv_activation"
    )
    
    if st.sidebar.button("添加卷积层", key="add_conv"):
        st.session_state.layers.append({
            'type': 'Conv2D',
            'filters': conv_filters,
            'kernel_size': conv_kernel,
            'strides': conv_strides,
            'activation': conv_activation
        })
        st.rerun()

elif layer_type == "MaxPooling2D":
    pool_size = st.sidebar.number_input(
        "池化大小",
        min_value=1,
        max_value=10,
        value=2,
        key="pool_size"
    )
    pool_strides = st.sidebar.number_input(
        "步长",
        min_value=1,
        max_value=10,
        value=2,
        key="pool_strides"
    )
    
    if st.sidebar.button("添加池化层", key="add_pool"):
        st.session_state.layers.append({
            'type': 'MaxPooling2D',
            'pool_size': pool_size,
            'strides': pool_strides
        })
        st.rerun()

elif layer_type == "Dropout":
    dropout_rate = st.sidebar.slider(
        "丢弃率",
        min_value=0.0,
        max_value=0.9,
        value=0.5,
        key="dropout_rate"
    )
    
    if st.sidebar.button("添加 Dropout 层", key="add_dropout"):
        st.session_state.layers.append({
            'type': 'Dropout',
            'rate': dropout_rate
        })
        st.rerun()

elif layer_type == "Flatten":
    if st.sidebar.button("添加 Flatten 层", key="add_flatten"):
        st.session_state.layers.append({
            'type': 'Flatten'
        })
        st.rerun()

# 历史配置管理
st.sidebar.markdown("---")
st.sidebar.subheader("📂 历史配置")

# 保存当前配置
config_name = st.sidebar.text_input(
    "配置名称",
    value=st.session_state.current_config_name,
    key="config_name_input"
)

if st.sidebar.button("💾 保存当前配置", key="save_config"):
    if config_name:
        db.save_config(
            name=config_name,
            layers=st.session_state.layers,
            input_shape=st.session_state.input_shape
        )
        st.sidebar.success(f"配置 '{config_name}' 已保存！")
        st.session_state.current_config_name = config_name
        time.sleep(0.5)
        st.rerun()
    else:
        st.sidebar.error("请输入配置名称")

# 加载历史配置
all_configs = db.get_all_configs()
if all_configs:
    config_names = [f"{config['name']} (ID: {config['id']})" for config in all_configs]
    selected_config_name = st.sidebar.selectbox(
        "选择历史配置",
        config_names,
        key="select_config"
    )
    
    selected_id = int(selected_config_name.split("(ID: ")[1].rstrip(")"))
    
    col1, col2, col3 = st.sidebar.columns(3)
    
    with col1:
        if st.button("📂 加载", key="load_config"):
            config = db.get_config(selected_id)
            if config:
                st.session_state.layers = config['layers']
                st.session_state.input_shape = config['input_shape']
                st.session_state.current_config_name = config['name']
                st.sidebar.success(f"配置 '{config['name']}' 已加载！")
                time.sleep(0.5)
                st.rerun()
    
    with col2:
        if st.button("🗑️ 删除", key="delete_config"):
            db.delete_config(selected_id)
            st.sidebar.success("配置已删除！")
            time.sleep(0.5)
            st.rerun()
    
    with col3:
        if st.button("🔄 清空", key="clear_config"):
            st.session_state.layers = []
            st.session_state.current_config_name = ""
            st.sidebar.success("配置已清空！")
            time.sleep(0.5)
            st.rerun()
else:
    st.sidebar.info("暂无历史配置")

# 主内容区域
tab1, tab2 = st.tabs(["📊 网络结构", "🎬 前向传播动画"])

with tab1:
    st.subheader("网络结构配置")
    
    # 显示输入层
    st.markdown("### 输入层")
    input_shape_str = ""
    if st.session_state.input_shape['type'] == 'Dense':
        input_shape_str = f"({st.session_state.input_shape['units']},)"
    else:
        input_shape_str = f"({st.session_state.input_shape['height']}, {st.session_state.input_shape['width']}, {st.session_state.input_shape['channels']})"
    st.info(f"类型: {st.session_state.input_shape['type']} | 形状: {input_shape_str}")
    
    # 显示当前层配置
    st.markdown("### 网络层")
    if not st.session_state.layers:
        st.warning("请添加网络层")
    else:
        for i, layer in enumerate(st.session_state.layers):
            col1, col2 = st.columns([9, 1])
            
            with col1:
                if layer['type'] == 'Dense':
                    st.info(f"**Dense ({i+1})**: units={layer['units']}, activation={layer['activation']}")
                elif layer['type'] == 'Conv2D':
                    st.info(f"**Conv2D ({i+1})**: filters={layer['filters']}, kernel_size={layer['kernel_size']}, strides={layer['strides']}, activation={layer['activation']}")
                elif layer['type'] == 'MaxPooling2D':
                    st.info(f"**MaxPooling2D ({i+1})**: pool_size={layer['pool_size']}, strides={layer['strides']}")
                elif layer['type'] == 'Dropout':
                    st.info(f"**Dropout ({i+1})**: rate={layer['rate']}")
                elif layer['type'] == 'Flatten':
                    st.info(f"**Flatten ({i+1})**: 将输入展平")
            
            with col2:
                if st.button(f"❌", key=f"delete_layer_{i}"):
                    st.session_state.layers.pop(i)
                    st.rerun()
    
    # 可视化网络结构
    st.markdown("### 网络结构可视化")
    
    def get_layer_color(layer_type, is_highlighted=False):
        colors = {
            'Input': {'normal': '#4285F4', 'highlight': '#1967D2'},
            'Dense': {'normal': '#34A853', 'highlight': '#0F9D58'},
            'Conv2D': {'normal': '#FBBC05', 'highlight': '#F29900'},
            'MaxPooling2D': {'normal': '#EA4335', 'highlight': '#D93025'},
            'Dropout': {'normal': '#9C27B0', 'highlight': '#7B1FA2'},
            'Flatten': {'normal': '#00BCD4', 'highlight': '#0097A7'}
        }
        return colors.get(layer_type, {'normal': '#607D8B', 'highlight': '#455A64'})['highlight' if is_highlighted else 'normal']
    
    def get_layer_style(layer_type):
        styles = {
            'Input': {'marker': 'o', 'size': 300, 'label': 'Input'},
            'Dense': {'marker': 'o', 'size': 300, 'label': 'Dense'},
            'Conv2D': {'marker': 's', 'size': 350, 'label': 'Conv2D'},
            'MaxPooling2D': {'marker': '^', 'size': 300, 'label': 'MaxPool'},
            'Dropout': {'marker': 'X', 'size': 250, 'label': 'Dropout'},
            'Flatten': {'marker': 'D', 'size': 250, 'label': 'Flatten'}
        }
        return styles.get(layer_type, {'marker': 'o', 'size': 200, 'label': 'Unknown'})
    
    def plot_network_structure(highlighted_layer=-1):
        total_layers = len(st.session_state.layers) + 1  # 输入层 + 隐藏层
        
        # 动态调整画布大小
        fig_width = max(14, 6 + total_layers * 2)
        fig_height = 10
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.set_axis_off()
        
        # 布局参数
        layer_spacing_x = 3.5  # 层之间的水平间距
        start_x = 2
        center_y = fig_height / 2
        
        # 计算每层的节点数量（用于可视化）
        def get_node_count(layer_type, layer_info=None, is_input=False):
            if is_input:
                if st.session_state.input_shape['type'] == 'Dense':
                    return min(st.session_state.input_shape['units'], 12)
                else:
                    return 8  # 对于卷积输入，固定显示数量
            if layer_type == 'Dense':
                return min(layer_info.get('units', 64), 12)
            elif layer_type == 'Conv2D':
                return min(layer_info.get('filters', 32), 10)
            elif layer_type == 'MaxPooling2D':
                return 6
            elif layer_type == 'Dropout':
                return 6
            elif layer_type == 'Flatten':
                return 8
            return 6
        
        # 绘制输入层
        input_is_highlighted = (highlighted_layer == -1)
        input_color = get_layer_color('Input', input_is_highlighted)
        input_node_count = get_node_count(None, None, is_input=True)
        
        # 输入层位置
        input_x = start_x
        input_node_spacing = 0.6
        input_start_y = center_y - (input_node_count - 1) * input_node_spacing / 2
        
        # 绘制输入层节点
        for j in range(input_node_count):
            y = input_start_y + j * input_node_spacing
            ax.scatter(
                input_x, y,
                s=300, c=input_color,
                marker='o', edgecolors='#ffffff',
                linewidths=2, alpha=0.9,
                zorder=10 if input_is_highlighted else 5
            )
        
        # 输入层标签
        input_label = "Input\n"
        if st.session_state.input_shape['type'] == 'Dense':
            input_label += f"({st.session_state.input_shape['units']},)"
        else:
            input_label += f"({st.session_state.input_shape['height']}×{st.session_state.input_shape['width']}×{st.session_state.input_shape['channels']})"
        
        ax.text(
            input_x, center_y - (input_node_count * input_node_spacing) / 2 - 0.8,
            input_label,
            fontsize=11, fontweight='bold' if input_is_highlighted else 'normal',
            ha='center', va='top',
            bbox=dict(
                boxstyle='round,pad=0.5',
                facecolor=input_color,
                alpha=0.3 if not input_is_highlighted else 0.6,
                edgecolor='none'
            ),
            zorder=20
        )
        
        # 绘制隐藏层
        prev_layer_x = input_x
        prev_node_count = input_node_count
        
        for i, layer in enumerate(st.session_state.layers):
            layer_type = layer['type']
            layer_is_highlighted = (i == highlighted_layer)
            layer_color = get_layer_color(layer_type, layer_is_highlighted)
            layer_style = get_layer_style(layer_type)
            
            layer_x = start_x + (i + 1) * layer_spacing_x
            layer_node_count = get_node_count(layer_type, layer)
            
            # 计算当前层节点位置
            layer_node_spacing = 0.6
            layer_start_y = center_y - (layer_node_count - 1) * layer_node_spacing / 2
            
            # 绘制连接线（从上层到当前层）
            connection_alpha = 0.3 if not layer_is_highlighted else 0.6
            connection_color = '#666666' if layer_type != 'Dropout' else '#999999'
            connection_linestyle = '-' if layer_type != 'Dropout' else '--'
            
            for prev_j in range(prev_node_count):
                prev_y = input_start_y + prev_j * input_node_spacing if i == 0 else \
                         center_y - (prev_node_count - 1) * 0.6 / 2 + prev_j * 0.6
                
                for curr_j in range(layer_node_count):
                    curr_y = layer_start_y + curr_j * layer_node_spacing
                    
                    # 只绘制部分连接线，避免过于拥挤
                    if (prev_j + curr_j) % 2 == 0 or layer_is_highlighted:
                        ax.plot(
                            [prev_layer_x + 0.3, layer_x - 0.3],
                            [prev_y, curr_y],
                            color=connection_color,
                            linestyle=connection_linestyle,
                            linewidth=1.5 if layer_is_highlighted else 0.8,
                            alpha=connection_alpha if not layer_is_highlighted else 0.8,
                            zorder=1 if not layer_is_highlighted else 8
                        )
            
            # 绘制当前层节点
            for j in range(layer_node_count):
                y = layer_start_y + j * layer_node_spacing
                ax.scatter(
                    layer_x, y,
                    s=layer_style['size'],
                    c=layer_color,
                    marker=layer_style['marker'],
                    edgecolors='#ffffff',
                    linewidths=2.5,
                    alpha=0.95 if layer_is_highlighted else 0.7,
                    zorder=15 if layer_is_highlighted else 5
                )
            
            # 层标签
            layer_label = f"{layer_type}\n"
            if layer_type == 'Dense':
                layer_label += f"units: {layer['units']}\nactivation: {layer['activation']}"
            elif layer_type == 'Conv2D':
                layer_label += f"filters: {layer['filters']}\nkernel: {layer['kernel_size']}×{layer['kernel_size']}\nstrides: {layer['strides']}"
            elif layer_type == 'MaxPooling2D':
                layer_label += f"pool: {layer['pool_size']}×{layer['pool_size']}\nstrides: {layer['strides']}"
            elif layer_type == 'Dropout':
                layer_label += f"rate: {layer['rate']}"
            elif layer_type == 'Flatten':
                layer_label += "将多维展平为一维"
            
            ax.text(
                layer_x, center_y - (layer_node_count * layer_node_spacing) / 2 - 0.8,
                layer_label,
                fontsize=10, fontweight='bold' if layer_is_highlighted else 'normal',
                ha='center', va='top',
                bbox=dict(
                    boxstyle='round,pad=0.5',
                    facecolor=layer_color,
                    alpha=0.25 if not layer_is_highlighted else 0.5,
                    edgecolor='none'
                ),
                zorder=20
            )
            
            # 更新前一层信息
            prev_layer_x = layer_x
            prev_node_count = layer_node_count
        
        # 添加图例
        legend_elements = [
            mpatches.Patch(facecolor=get_layer_color('Input'), edgecolor='white', label='Input'),
            mpatches.Patch(facecolor=get_layer_color('Dense'), edgecolor='white', label='Dense (全连接)'),
            mpatches.Patch(facecolor=get_layer_color('Conv2D'), edgecolor='white', label='Conv2D (卷积)'),
            mpatches.Patch(facecolor=get_layer_color('MaxPooling2D'), edgecolor='white', label='MaxPooling2D (池化)'),
            mpatches.Patch(facecolor=get_layer_color('Dropout'), edgecolor='white', label='Dropout (丢弃)'),
            mpatches.Patch(facecolor=get_layer_color('Flatten'), edgecolor='white', label='Flatten (展平)')
        ]
        
        ax.legend(
            handles=legend_elements,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.98),
            ncol=6,
            fontsize=10,
            framealpha=0.9,
            facecolor='#f8f9fa',
            edgecolor='#e9ecef'
        )
        
        # 添加动画状态提示
        if highlighted_layer >= -1:
            status_text = ""
            if highlighted_layer == -1:
                status_text = "🔄 前向传播: 输入层 (Input)"
            elif highlighted_layer < len(st.session_state.layers):
                status_text = f"🔄 前向传播: 第 {highlighted_layer + 1} 层 ({st.session_state.layers[highlighted_layer]['type']})"
            else:
                status_text = "✅ 前向传播完成"
            
            ax.text(
                0.5, 0.02, status_text,
                fontsize=14, fontweight='bold',
                ha='center', va='bottom',
                transform=ax.transAxes,
                bbox=dict(
                    boxstyle='round,pad=0.6',
                    facecolor='#E3F2FD',
                    alpha=0.9,
                    edgecolor='#2196F3'
                )
            )
        
        # 设置坐标轴范围
        ax.set_xlim(0, start_x + total_layers * layer_spacing_x + 2)
        ax.set_ylim(0, fig_height)
        
        plt.tight_layout()
        return fig
    
    # 显示静态网络结构
    st.pyplot(plot_network_structure())

with tab2:
    st.subheader("前向传播动画")
    
    if not st.session_state.layers:
        st.warning("请先添加网络层以观看动画")
    else:
        # 动画控制面板
        with st.container():
            st.markdown("#### 动画控制")
            control_col1, control_col2, control_col3, control_col4 = st.columns([2, 2, 2, 2])
            
            with control_col1:
                animation_speed = st.slider(
                    "动画速度 (秒/层)",
                    min_value=0.2,
                    max_value=3.0,
                    value=1.0,
                    key="animation_speed_tab2"
                )
            
            with control_col2:
                st.markdown("<br>", unsafe_allow_html=True)
                play_button = st.button(
                    "▶️ 播放动画", 
                    key="play_animation_tab2",
                    use_container_width=True
                )
            
            with control_col3:
                st.markdown("<br>", unsafe_allow_html=True)
                pause_button = st.button(
                    "⏹️ 重置", 
                    key="reset_animation_tab2",
                    use_container_width=True
                )
            
            with control_col4:
                st.markdown("<br>", unsafe_allow_html=True)
                step_mode = st.checkbox(
                    "单步模式", 
                    key="step_mode_tab2",
                    value=False
                )
        
        # 动画显示区域
        st.markdown("#### 网络可视化")
        animation_placeholder = st.empty()
        
        # 进度显示
        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # 单步模式控制
        if step_mode and not st.session_state.animation_running:
            step_col1, step_col2, step_col3 = st.columns([1, 1, 1])
            with step_col1:
                prev_step = st.button("⬅️ 上一层", key="prev_step")
            with step_col2:
                next_step = st.button("➡️ 下一层", key="next_step")
            with step_col3:
                reset_step = st.button("🔄 回到输入层", key="reset_step")
            
            # 处理单步操作
            if prev_step:
                if st.session_state.highlighted_layer > -1:
                    st.session_state.highlighted_layer -= 1
            elif next_step:
                if st.session_state.highlighted_layer < len(st.session_state.layers):
                    st.session_state.highlighted_layer += 1
            elif reset_step:
                st.session_state.highlighted_layer = -1
        
        # 处理播放按钮
        if play_button:
            st.session_state.animation_running = True
            st.session_state.highlighted_layer = -1
        
        # 处理重置按钮
        if pause_button:
            st.session_state.animation_running = False
            st.session_state.highlighted_layer = -1
        
        # 动画播放逻辑
        if st.session_state.animation_running and not step_mode:
            # 计算总层数
            total_steps = len(st.session_state.layers) + 1  # 输入层 + 所有隐藏层
            
            # 创建进度条
            progress_bar = progress_placeholder.progress(0)
            
            # 播放动画
            for step in range(total_steps):
                current_layer = step - 1  # -1 表示输入层
                st.session_state.highlighted_layer = current_layer
                
                # 更新进度
                progress_bar.progress((step + 1) / total_steps)
                
                # 更新状态
                if current_layer == -1:
                    status_text = f"🔄 第 {step + 1}/{total_steps} 步: 输入层 (Input) - 数据正在流入网络"
                elif current_layer < len(st.session_state.layers):
                    layer = st.session_state.layers[current_layer]
                    status_text = f"🔄 第 {step + 1}/{total_steps} 步: 第 {current_layer + 1} 层 ({layer['type']}) - 数据正在处理中"
                else:
                    status_text = f"✅ 第 {step + 1}/{total_steps} 步: 前向传播完成"
                
                status_placeholder.info(status_text)
                
                # 显示当前帧
                animation_placeholder.pyplot(plot_network_structure(current_layer))
                
                # 等待
                time.sleep(animation_speed)
            
            # 动画结束
            st.session_state.animation_running = False
            st.session_state.highlighted_layer = -1
            
            # 显示最终状态
            progress_bar.progress(1.0)
            status_placeholder.success("✅ 前向传播动画播放完成！数据已通过所有网络层。")
            animation_placeholder.pyplot(plot_network_structure())
        
        else:
            # 显示静态状态或单步模式
            animation_placeholder.pyplot(plot_network_structure(st.session_state.highlighted_layer))
            
            # 显示当前状态
            if step_mode:
                if st.session_state.highlighted_layer == -1:
                    status_placeholder.info("📍 当前位置: 输入层 (Input)")
                elif st.session_state.highlighted_layer < len(st.session_state.layers):
                    layer = st.session_state.layers[st.session_state.highlighted_layer]
                    status_placeholder.info(f"📍 当前位置: 第 {st.session_state.highlighted_layer + 1} 层 ({layer['type']})")
                else:
                    status_placeholder.success("📍 当前位置: 输出完成")
            else:
                if st.session_state.highlighted_layer == -1:
                    status_placeholder.info("💡 点击 '▶️ 播放动画' 按钮开始观看前向传播过程，或勾选 '单步模式' 进行逐帧查看")

# 添加页脚
st.markdown("---")
st.markdown("**ML Animation Studio** - 让神经网络可视化变得简单")
