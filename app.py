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
    
    def plot_network_structure(highlighted_layer=-1):
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_axis_off()
        
        # 计算布局
        total_layers = len(st.session_state.layers) + 2  # 输入层 + 隐藏层 + 输出层
        layer_spacing = 1.5
        start_x = 1
        
        # 绘制输入层
        input_color = '#2196F3' if highlighted_layer == -1 else '#90CAF9'
        input_node_count = 10  # 简化显示
        
        # 输入层标签
        input_label = "Input"
        if st.session_state.input_shape['type'] == 'Dense':
            input_label += f" ({st.session_state.input_shape['units']})"
        else:
            input_label += f" ({st.session_state.input_shape['height']}×{st.session_state.input_shape['width']}×{st.session_state.input_shape['channels']})"
        
        ax.text(
            start_x, 0.5, input_label,
            fontsize=12, fontweight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.8', facecolor=input_color, alpha=0.9)
        )
        
        # 绘制隐藏层
        for i, layer in enumerate(st.session_state.layers):
            layer_x = start_x + (i + 1) * layer_spacing
            is_highlighted = (i == highlighted_layer)
            layer_color = '#FF9800' if is_highlighted else '#FFCC80'
            
            # 层标签
            layer_label = ""
            if layer['type'] == 'Dense':
                layer_label = f"Dense ({layer['units']})"
            elif layer['type'] == 'Conv2D':
                layer_label = f"Conv2D ({layer['filters']})"
            elif layer['type'] == 'MaxPooling2D':
                layer_label = f"MaxPooling2D"
            elif layer['type'] == 'Dropout':
                layer_label = f"Dropout ({layer['rate']})"
            elif layer['type'] == 'Flatten':
                layer_label = "Flatten"
            
            ax.text(
                layer_x, 0.5, layer_label,
                fontsize=12, fontweight='bold' if is_highlighted else 'normal',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.8', facecolor=layer_color, alpha=0.9)
            )
            
            # 绘制连接线
            prev_x = start_x + i * layer_spacing
            ax.plot(
                [prev_x + 0.8, layer_x - 0.8], [0.5, 0.5],
                color='#666666', linewidth=2,
                linestyle='--' if layer['type'] == 'Dropout' else '-'
            )
        
        # 设置坐标轴范围
        ax.set_xlim(0, start_x + total_layers * layer_spacing)
        ax.set_ylim(0, 1)
        
        return fig
    
    # 显示静态网络结构
    st.pyplot(plot_network_structure())

with tab2:
    st.subheader("前向传播动画")
    
    if not st.session_state.layers:
        st.warning("请先添加网络层以观看动画")
    else:
        col1, col2 = st.columns([1, 3])
        
        with col1:
            animation_speed = st.slider(
                "动画速度 (秒/层)",
                min_value=0.1,
                max_value=2.0,
                value=0.8,
                key="animation_speed"
            )
            
            if st.button("▶️ 播放动画", key="play_animation"):
                st.session_state.animation_running = True
                st.session_state.highlighted_layer = -1
        
        with col2:
            animation_placeholder = st.empty()
            
            # 动画播放逻辑
            if st.session_state.animation_running:
                # 输入层
                st.session_state.highlighted_layer = -1
                animation_placeholder.pyplot(plot_network_structure(-1))
                time.sleep(animation_speed)
                
                # 逐层高亮
                for i in range(len(st.session_state.layers)):
                    st.session_state.highlighted_layer = i
                    animation_placeholder.pyplot(plot_network_structure(i))
                    time.sleep(animation_speed)
                
                st.session_state.animation_running = False
                st.session_state.highlighted_layer = -1
                animation_placeholder.pyplot(plot_network_structure())
            else:
                animation_placeholder.pyplot(plot_network_structure())

# 添加页脚
st.markdown("---")
st.markdown("**ML Animation Studio** - 让神经网络可视化变得简单")
