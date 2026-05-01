import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import time
import platform
from db import DatabaseManager

# 配置 Matplotlib 中文字体支持
def configure_chinese_font():
    system = platform.system()
    if system == 'Windows':
        # Windows 系统常用中文字体
        font_names = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong']
        for font_name in font_names:
            try:
                plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                # 测试是否能正确显示中文
                fig_test, ax_test = plt.subplots()
                ax_test.text(0.5, 0.5, '测试中文', fontsize=12)
                plt.close(fig_test)
                break
            except:
                continue
    elif system == 'Darwin':  # macOS
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'STHeiti'] + plt.rcParams['font.sans-serif']
    else:  # Linux
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC'] + plt.rcParams['font.sans-serif']
    
    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False
    # 设置默认字体大小
    plt.rcParams['font.size'] = 10

# 应用字体配置
configure_chinese_font()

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
            'Input': {'normal': '#4285F4', 'highlight': '#1967D2', 'light': '#E3F2FD'},
            'Dense': {'normal': '#34A853', 'highlight': '#0F9D58', 'light': '#E8F5E9'},
            'Conv2D': {'normal': '#FBBC05', 'highlight': '#F29900', 'light': '#FFFDE7'},
            'MaxPooling2D': {'normal': '#EA4335', 'highlight': '#D93025', 'light': '#FFEBEE'},
            'Dropout': {'normal': '#9C27B0', 'highlight': '#7B1FA2', 'light': '#F3E5F5'},
            'Flatten': {'normal': '#00BCD4', 'highlight': '#0097A7', 'light': '#E0F7FA'}
        }
        return colors.get(layer_type, {'normal': '#607D8B', 'highlight': '#455A64', 'light': '#ECEFF1'})
    
    def get_layer_chinese_name(layer_type):
        chinese_names = {
            'Input': '输入层',
            'Dense': '全连接层',
            'Conv2D': '卷积层',
            'MaxPooling2D': '池化层',
            'Dropout': '丢弃层',
            'Flatten': '展平层'
        }
        return chinese_names.get(layer_type, layer_type)
    
    def get_layer_style(layer_type):
        styles = {
            'Input': {'marker': 'o', 'size': 400, 'label': 'Input'},
            'Dense': {'marker': 'o', 'size': 400, 'label': 'Dense'},
            'Conv2D': {'marker': 's', 'size': 450, 'label': 'Conv2D'},
            'MaxPooling2D': {'marker': '^', 'size': 400, 'label': 'MaxPool'},
            'Dropout': {'marker': 'X', 'size': 350, 'label': 'Dropout'},
            'Flatten': {'marker': 'D', 'size': 350, 'label': 'Flatten'}
        }
        return styles.get(layer_type, {'marker': 'o', 'size': 300, 'label': 'Unknown'})
    
    def get_layer_label(layer_type, layer_info=None, is_input=False):
        if is_input:
            if st.session_state.input_shape['type'] == 'Dense':
                return f"输入层\n({st.session_state.input_shape['units']},)"
            else:
                return f"输入层\n({st.session_state.input_shape['height']}×{st.session_state.input_shape['width']}×{st.session_state.input_shape['channels']})"
        
        if layer_type == 'Dense':
            return f"全连接层\n单元数: {layer_info['units']}\n激活: {layer_info['activation']}"
        elif layer_type == 'Conv2D':
            return f"卷积层\n卷积核: {layer_info['filters']}\n大小: {layer_info['kernel_size']}×{layer_info['kernel_size']}\n步长: {layer_info['strides']}"
        elif layer_type == 'MaxPooling2D':
            return f"池化层\n池化大小: {layer_info['pool_size']}×{layer_info['pool_size']}\n步长: {layer_info['strides']}"
        elif layer_type == 'Dropout':
            return f"丢弃层\n丢弃率: {layer_info['rate']}"
        elif layer_type == 'Flatten':
            return f"展平层\n将多维展平为一维"
        return layer_type
    
    def plot_network_structure(highlighted_layer=-1):
        total_layers = len(st.session_state.layers) + 1  # 输入层 + 隐藏层
        
        # 动态调整画布大小 - 根据层数和标签复杂度
        base_width = 16
        layer_width = 4.5  # 每层的宽度
        fig_width = max(base_width, 8 + total_layers * layer_width)
        
        # 根据层数调整高度，确保有足够空间放置标签
        base_height = 12
        extra_height_per_label = 1.5  # 每个标签需要的额外高度
        fig_height = base_height + extra_height_per_label
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.set_axis_off()
        
        # 布局参数
        layer_spacing_x = 4.5  # 层之间的水平间距 - 增加间距避免拥挤
        start_x = 3
        
        # 计算中心区域
        center_y = fig_height / 2
        
        # 计算每层的节点数量（用于可视化）
        def get_node_count(layer_type, layer_info=None, is_input=False):
            if is_input:
                if st.session_state.input_shape['type'] == 'Dense':
                    return min(st.session_state.input_shape['units'], 10)  # 减少节点数避免拥挤
                else:
                    return 8
            if layer_type == 'Dense':
                return min(layer_info.get('units', 64), 10)
            elif layer_type == 'Conv2D':
                return min(layer_info.get('filters', 32), 8)
            elif layer_type == 'MaxPooling2D':
                return 6
            elif layer_type == 'Dropout':
                return 6
            elif layer_type == 'Flatten':
                return 8
            return 6
        
        # 存储所有层的信息，用于布局计算
        layer_info_list = []
        
        # 添加输入层信息
        input_node_count = get_node_count(None, None, is_input=True)
        layer_info_list.append({
            'type': 'Input',
            'node_count': input_node_count,
            'x': start_x,
            'is_input': True,
            'index': -1
        })
        
        # 添加隐藏层信息
        for i, layer in enumerate(st.session_state.layers):
            layer_node_count = get_node_count(layer['type'], layer)
            layer_info_list.append({
                'type': layer['type'],
                'node_count': layer_node_count,
                'x': start_x + (i + 1) * layer_spacing_x,
                'is_input': False,
                'index': i,
                'info': layer
            })
        
        # 计算最大节点数，用于确定垂直空间
        max_node_count = max([li['node_count'] for li in layer_info_list])
        node_spacing = 0.7  # 节点之间的垂直间距
        total_node_height = (max_node_count - 1) * node_spacing
        
        # 绘制连接线 - 先绘制连接线，这样节点会在上面
        for i in range(len(layer_info_list) - 1):
            curr_layer = layer_info_list[i]
            next_layer = layer_info_list[i + 1]
            
            curr_is_highlighted = (curr_layer['index'] == highlighted_layer)
            next_is_highlighted = (next_layer['index'] == highlighted_layer)
            is_connected_highlighted = curr_is_highlighted or next_is_highlighted
            
            # 计算当前层节点位置
            curr_start_y = center_y - (curr_layer['node_count'] - 1) * node_spacing / 2
            next_start_y = center_y - (next_layer['node_count'] - 1) * node_spacing / 2
            
            # 连接线样式
            connection_alpha = 0.25 if not is_connected_highlighted else 0.6
            connection_color = '#555555' if next_layer['type'] != 'Dropout' else '#888888'
            connection_linestyle = '-' if next_layer['type'] != 'Dropout' else '--'
            connection_linewidth = 1.2 if is_connected_highlighted else 0.6
            
            # 绘制连接线 - 只绘制部分连接线避免过于拥挤
            for j in range(curr_layer['node_count']):
                for k in range(next_layer['node_count']):
                    # 智能选择连接线：对于非高亮层，只绘制部分连接
                    if not is_connected_highlighted:
                        if (j + k) % 3 != 0:  # 减少连接数
                            continue
                        if j > 3 and k > 3:  # 对于较多节点，只显示部分
                            continue
                    
                    curr_y = curr_start_y + j * node_spacing
                    next_y = next_start_y + k * node_spacing
                    
                    ax.plot(
                        [curr_layer['x'] + 0.35, next_layer['x'] - 0.35],
                        [curr_y, next_y],
                        color=connection_color,
                        linestyle=connection_linestyle,
                        linewidth=connection_linewidth,
                        alpha=connection_alpha,
                        zorder=1
                    )
        
        # 绘制节点和标签
        for layer_info in layer_info_list:
            layer_type = layer_info['type']
            layer_index = layer_info['index']
            is_highlighted = (layer_index == highlighted_layer)
            layer_colors = get_layer_color(layer_type, is_highlighted)
            layer_style = get_layer_style(layer_type)
            
            # 计算节点位置
            node_count = layer_info['node_count']
            start_y = center_y - (node_count - 1) * node_spacing / 2
            layer_x = layer_info['x']
            
            # 绘制节点
            for j in range(node_count):
                y = start_y + j * node_spacing
                
                # 节点外圈（高亮时更明显）
                if is_highlighted:
                    ax.scatter(
                        layer_x, y,
                        s=layer_style['size'] * 1.3,
                        c='#FFFFFF',
                        marker=layer_style['marker'],
                        edgecolors=layer_colors['highlight'],
                        linewidths=3,
                        alpha=1.0,
                        zorder=8
                    )
                
                # 主节点
                ax.scatter(
                    layer_x, y,
                    s=layer_style['size'],
                    c=layer_colors['highlight'] if is_highlighted else layer_colors['normal'],
                    marker=layer_style['marker'],
                    edgecolors='#FFFFFF',
                    linewidths=2.5 if is_highlighted else 2,
                    alpha=0.95 if is_highlighted else 0.85,
                    zorder=10 if is_highlighted else 5
                )
            
            # 获取层标签
            layer_label = get_layer_label(
                layer_type, 
                layer_info.get('info'), 
                layer_info['is_input']
            )
            
            # 计算标签位置 - 使用交替布局避免重叠
            # 偶数层（包括输入层）放在上方，奇数层放在下方
            # 但对于复杂标签，可能需要调整
            layer_idx = layer_info_list.index(layer_info)
            
            # 动态确定标签位置
            # 检查标签行数
            label_lines = layer_label.count('\n') + 1
            
            # 交替放置标签，但对于多行标签给予更多空间
            if layer_idx % 2 == 0:
                # 放在上方
                label_y = center_y + total_node_height / 2 + 1.0
                va_align = 'bottom'
            else:
                # 放在下方
                label_y = center_y - total_node_height / 2 - 1.0
                va_align = 'top'
            
            # 调整字体大小 - 根据层数和标签复杂度
            if total_layers > 6:
                font_size = 8.5
            elif total_layers > 4:
                font_size = 9
            else:
                font_size = 10
            
            # 绘制标签背景
            bbox_props = dict(
                boxstyle='round,pad=0.6',
                facecolor=layer_colors['light'],
                edgecolor=layer_colors['highlight'] if is_highlighted else layer_colors['normal'],
                linewidth=2 if is_highlighted else 1,
                alpha=0.95
            )
            
            # 绘制标签
            ax.text(
                layer_x, label_y,
                layer_label,
                fontsize=font_size,
                fontweight='bold' if is_highlighted else 'normal',
                ha='center',
                va=va_align,
                bbox=bbox_props,
                zorder=20,
                linespacing=1.3
            )
        
        # 添加图例 - 放在底部，避免遮挡
        legend_elements = [
            mpatches.Patch(
                facecolor=get_layer_color('Input')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'输入层 (Input)'
            ),
            mpatches.Patch(
                facecolor=get_layer_color('Dense')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'全连接层 (Dense)'
            ),
            mpatches.Patch(
                facecolor=get_layer_color('Conv2D')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'卷积层 (Conv2D)'
            ),
            mpatches.Patch(
                facecolor=get_layer_color('MaxPooling2D')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'池化层 (MaxPooling2D)'
            ),
            mpatches.Patch(
                facecolor=get_layer_color('Dropout')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'丢弃层 (Dropout)'
            ),
            mpatches.Patch(
                facecolor=get_layer_color('Flatten')['normal'],
                edgecolor='white',
                linewidth=2,
                label=f'展平层 (Flatten)'
            )
        ]
        
        # 图例放在底部
        ax.legend(
            handles=legend_elements,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.98),
            ncol=3,
            fontsize=9,
            framealpha=0.95,
            facecolor='#FAFAFA',
            edgecolor='#E0E0E0',
            borderpad=1,
            labelspacing=1,
            columnspacing=2
        )
        
        # 添加动画状态提示 - 放在底部中央
        if highlighted_layer >= -1:
            status_text = ""
            if highlighted_layer == -1:
                status_text = "🔄 前向传播: 输入层 (Input) - 数据正在流入网络"
            elif highlighted_layer < len(st.session_state.layers):
                layer = st.session_state.layers[highlighted_layer]
                chinese_name = get_layer_chinese_name(layer['type'])
                status_text = f"🔄 前向传播: 第 {highlighted_layer + 1} 层 - {chinese_name} ({layer['type']}) - 数据正在处理中"
            else:
                status_text = "✅ 前向传播完成 - 数据已通过所有网络层"
            
            # 底部提示
            ax.text(
                0.5, 0.03, status_text,
                fontsize=12,
                fontweight='bold',
                ha='center',
                va='bottom',
                transform=ax.transAxes,
                bbox=dict(
                    boxstyle='round,pad=0.8',
                    facecolor='#E3F2FD',
                    edgecolor='#2196F3',
                    linewidth=2,
                    alpha=0.95
                ),
                zorder=30
            )
        
        # 设置坐标轴范围 - 确保所有元素都在视野内
        left_margin = 1
        right_margin = 1
        ax.set_xlim(
            left_margin, 
            start_x + (total_layers - 1) * layer_spacing_x + right_margin
        )
        
        # 确保有足够的垂直空间
        bottom_margin = 2
        top_margin = 2
        ax.set_ylim(
            bottom_margin,
            fig_height - top_margin
        )
        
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
                    chinese_name = get_layer_chinese_name(layer['type'])
                    status_text = f"🔄 第 {step + 1}/{total_steps} 步: 第 {current_layer + 1} 层 - {chinese_name} ({layer['type']}) - 数据正在处理中"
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
                    chinese_name = get_layer_chinese_name(layer['type'])
                    status_placeholder.info(f"📍 当前位置: 第 {st.session_state.highlighted_layer + 1} 层 - {chinese_name} ({layer['type']})")
                else:
                    status_placeholder.success("📍 当前位置: 输出完成")
            else:
                if st.session_state.highlighted_layer == -1:
                    status_placeholder.info("💡 点击 '▶️ 播放动画' 按钮开始观看前向传播过程，或勾选 '单步模式' 进行逐帧查看")

# 添加页脚
st.markdown("---")
st.markdown("**ML Animation Studio** - 让神经网络可视化变得简单")
