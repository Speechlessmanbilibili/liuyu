//! 纯浅色苹果风视觉令牌与 GPUI 通用组件构建原语。
//!
//! 视觉系统：
//! - 中性纯浅色画布（#F4F5F7）、侧边栏（#F8F9FB）、纯白卡片（#FFFFFF）；
//! - 温润低饱和石板蓝强调色（#4A739C）、克制浅灰细边框（#E3E6EC）与清晰文本层级；
//! - 锁定全局 gpui-component 为 Light 浅色模式并采用微软雅黑 UI 字体族保证中文清晰锐利。

use gpui::{
    div, px, rgb, rgba, App, BoxShadow, ClickEvent, Div, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::theme::{Theme, ThemeMode};

pub const FONT_UI: &str = "Microsoft YaHei UI";

// 低饱和温润浅灰蓝调色板常量
pub const BG_CANVAS: u32 = 0xF4F5F7;
pub const BG_SIDEBAR: u32 = 0xF8F9FB;
pub const BG_CARD: u32 = 0xFFFFFF;
pub const BG_SUBTLE: u32 = 0xEFF1F5;
pub const BG_HOVER: u32 = 0xE7EBF1;
pub const BORDER_LINE: u32 = 0xE3E6EC;
pub const BORDER_STRONG: u32 = 0xCFD5DE;

pub const TEXT_PRIMARY: u32 = 0x1F242B;
pub const TEXT_SECONDARY: u32 = 0x636B77;
pub const TEXT_MUTED: u32 = 0x8A929E;

pub const ACCENT_BLUE: u32 = 0x4A739C;
pub const ACCENT_BLUE_HOVER: u32 = 0x3E6388;
pub const ACCENT_BLUE_SOFT: u32 = 0xEEF3F8;
pub const ACCENT_BLUE_BORDER: u32 = 0xC7D6E6;

pub const STATUS_RED: u32 = 0xBA5754;
pub const STATUS_RED_SOFT: u32 = 0xFAF0F0;
pub const STATUS_GREEN: u32 = 0x3D8B68;
pub const STATUS_GREEN_SOFT: u32 = 0xEDF6F1;
pub const STATUS_AMBER: u32 = 0xB27D3B;
pub const STATUS_AMBER_SOFT: u32 = 0xFAF4EA;
pub const AGENT_INDIGO: u32 = 0x64679A;
pub const AGENT_INDIGO_SOFT: u32 = 0xF1F1F8;

/// 初始化纯浅色全局主题（覆盖 gpui-component 的 Input 与全局组件颜色）
pub fn apply_light_theme(cx: &mut App) {
    Theme::change(ThemeMode::Light, None, cx);
    let theme = Theme::global_mut(cx);
    theme.font_family = SharedString::from(FONT_UI);
    theme.font_size = px(13.5);
    theme.radius = px(8.0);
    theme.radius_lg = px(12.0);
    theme.colors.background = Hsla::from(rgb(BG_CANVAS));
    theme.colors.foreground = Hsla::from(rgb(TEXT_PRIMARY));
    theme.colors.input = Hsla::from(rgb(BORDER_STRONG));
    theme.colors.border = Hsla::from(rgb(BORDER_LINE));
    theme.colors.ring = Hsla::from(rgb(ACCENT_BLUE));
    theme.colors.primary = Hsla::from(rgb(ACCENT_BLUE));
    theme.colors.primary_foreground = Hsla::from(rgb(0xFFFFFF));
    theme.colors.secondary = Hsla::from(rgb(BG_SUBTLE));
    theme.colors.secondary_foreground = Hsla::from(rgb(TEXT_PRIMARY));
    theme.colors.muted = Hsla::from(rgb(BG_SUBTLE));
    theme.colors.muted_foreground = Hsla::from(rgb(TEXT_SECONDARY));
}

pub fn card_shadow() -> Vec<BoxShadow> {
    vec![BoxShadow {
        color: Hsla::from(rgba(0x0000000A)),
        offset: gpui::point(px(0.0), px(1.0)),
        blur_radius: px(4.0),
        spread_radius: px(0.0),
    }]
}

/// 统一纯白圆角卡片容器（设置 min_w_0 防止长文本横向撑出视口导致右边框裁切）
pub fn card() -> Div {
    div()
        .w_full()
        .min_w_0()
        .bg(rgb(BG_CARD))
        .border_1()
        .border_color(rgb(BORDER_LINE))
        .rounded(px(12.0))
        .p(px(18.0))
        .shadow(card_shadow())
        .flex()
        .flex_col()
        .gap(px(14.0))
}

/// 分组卡片标题栏
pub fn card_header(title: impl Into<SharedString>, subtitle: Option<&str>) -> Div {
    let mut box_div = div().flex().flex_col().gap(px(3.0)).child(
        div()
            .text_size(px(14.5))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(rgb(TEXT_PRIMARY))
            .child(title.into()),
    );
    if let Some(sub) = subtitle {
        box_div = box_div.child(
            div()
                .text_size(px(12.0))
                .text_color(rgb(TEXT_SECONDARY))
                .child(SharedString::from(sub.to_string())),
        );
    }
    box_div
}

/// 轻薄横线分隔符
pub fn hairline() -> Div {
    div().w_full().h(px(1.0)).bg(rgb(BORDER_LINE))
}

/// 单行设置项（左侧主副文案，右侧自定义控件）
pub fn setting_row(
    title: impl Into<SharedString>,
    desc: impl Into<SharedString>,
    control: impl IntoElement,
) -> Div {
    div()
        .w_full()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(TEXT_PRIMARY))
                        .child(title.into()),
                )
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(rgb(TEXT_SECONDARY))
                        .child(desc.into()),
                ),
        )
        .child(div().flex_shrink_0().child(control))
}

/// 苹果风格切换开关（纯 GPUI 渲染，零依赖且响应瞬时）
pub fn apple_switch<F>(id: impl Into<SharedString>, checked: bool, on_toggle: F) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let track_bg = if checked {
        rgb(ACCENT_BLUE)
    } else {
        rgb(0xCFD5DE)
    };
    let knob_offset = if checked { px(18.0) } else { px(2.0) };

    div()
        .id(id.into())
        .w(px(38.0))
        .h(px(22.0))
        .rounded(px(999.0))
        .bg(track_bg)
        .relative()
        .cursor_pointer()
        .on_click(on_toggle)
        .child(
            div()
                .w(px(18.0))
                .h(px(18.0))
                .rounded(px(999.0))
                .bg(rgb(0xFFFFFF))
                .absolute()
                .top(px(2.0))
                .left(knob_offset)
                .shadow(vec![BoxShadow {
                    color: Hsla::from(rgba(0x00000022)),
                    offset: gpui::point(px(0.0), px(1.0)),
                    blur_radius: px(2.0),
                    spread_radius: px(0.0),
                }]),
        )
}

/// 胶囊标签徽章
pub fn badge(label: impl Into<SharedString>, bg_hex: u32, fg_hex: u32) -> Div {
    div()
        .px(px(8.0))
        .py(px(2.5))
        .rounded(px(999.0))
        .bg(rgb(bg_hex))
        .text_color(rgb(fg_hex))
        .text_size(px(11.5))
        .font_weight(FontWeight::MEDIUM)
        .child(label.into())
}

/// 主操作按钮（低饱和石板蓝实心）
pub fn primary_button<F>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    disabled: bool,
    on_click: F,
) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let bg = if disabled {
        rgb(0xAEBFD1)
    } else {
        rgb(ACCENT_BLUE)
    };
    let el = div()
        .id(id.into())
        .px(px(14.0))
        .py(px(7.0))
        .rounded(px(8.0))
        .bg(bg)
        .text_color(rgb(0xFFFFFF))
        .text_size(px(13.0))
        .font_weight(FontWeight::MEDIUM);

    if disabled {
        el.child(label.into())
    } else {
        el.cursor_pointer()
            .hover(|s| s.bg(rgb(ACCENT_BLUE_HOVER)))
            .on_click(on_click)
            .child(label.into())
    }
}

/// 次操作按钮（纯白细框浅灰悬浮）
pub fn secondary_button<F>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    active: bool,
    on_click: F,
) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let (bg, border, fg) = if active {
        (rgb(ACCENT_BLUE_SOFT), rgb(ACCENT_BLUE_BORDER), rgb(ACCENT_BLUE))
    } else {
        (rgb(BG_CARD), rgb(BORDER_STRONG), rgb(TEXT_PRIMARY))
    };

    div()
        .id(id.into())
        .px(px(12.0))
        .py(px(6.0))
        .rounded(px(8.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .text_size(px(12.5))
        .font_weight(FontWeight::MEDIUM)
        .cursor_pointer()
        .hover(move |s| {
            if active {
                s.bg(rgb(ACCENT_BLUE_SOFT))
            } else {
                s.bg(rgb(BG_SUBTLE))
            }
        })
        .on_click(on_click)
        .child(label.into())
}

/// 小号选项标签按钮（用于快捷键、服务商、设备快速切换）
pub fn option_chip<F>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    selected: bool,
    on_click: F,
) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let (bg, border, fg) = if selected {
        (rgb(ACCENT_BLUE_SOFT), rgb(ACCENT_BLUE), rgb(ACCENT_BLUE))
    } else {
        (rgb(BG_SUBTLE), rgb(BORDER_LINE), rgb(TEXT_PRIMARY))
    };

    div()
        .id(id.into())
        .px(px(11.0))
        .py(px(5.5))
        .rounded(px(8.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .text_size(px(12.5))
        .font_weight(if selected {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::NORMAL
        })
        .cursor_pointer()
        .hover(move |s| {
            if selected {
                s.bg(rgb(ACCENT_BLUE_SOFT))
            } else {
                s.bg(rgb(BG_HOVER))
            }
        })
        .on_click(on_click)
        .child(label.into())
}

/// 苹果风格分段选择器
pub fn segmented_option<F>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    selected: bool,
    on_click: F,
) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let mut item = div()
        .id(id.into())
        .px(px(12.0))
        .py(px(5.0))
        .rounded(px(7.0))
        .text_size(px(12.5))
        .cursor_pointer()
        .on_click(on_click);

    if selected {
        item = item
            .bg(rgb(BG_CARD))
            .text_color(rgb(TEXT_PRIMARY))
            .font_weight(FontWeight::SEMIBOLD)
            .shadow(vec![BoxShadow {
                color: Hsla::from(rgba(0x00000014)),
                offset: gpui::point(px(0.0), px(1.0)),
                blur_radius: px(2.0),
                spread_radius: px(0.0),
            }]);
    } else {
        item = item
            .text_color(rgb(TEXT_SECONDARY))
            .hover(|s| s.text_color(rgb(TEXT_PRIMARY)));
    }

    item.child(label.into())
}

pub fn segmented_group() -> Div {
    div()
        .p(px(3.0))
        .rounded(px(9.0))
        .bg(rgb(BG_SUBTLE))
        .border_1()
        .border_color(rgb(BORDER_LINE))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(2.0))
}

/// 小圆点状态指示器
pub fn status_dot(color_hex: u32, size: f32) -> Div {
    div()
        .w(px(size))
        .h(px(size))
        .rounded(px(999.0))
        .bg(rgb(color_hex))
        .flex_shrink_0()
}
