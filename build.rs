// 构建脚本：将应用图标嵌入 Windows 可执行文件，并自动把 sherpa-onnx 与 onnxruntime 动态库复制到目标输出目录

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=vendor/sherpa-onnx/sherpa-onnx-c-api.dll");
    println!("cargo:rerun-if-changed=vendor/sherpa-onnx/onnxruntime.dll");
    println!("cargo:rerun-if-changed=assets/icon.ico");

    // 嵌入 Windows 应用图标
    #[cfg(target_os = "windows")]
    {
        let ico = PathBuf::from("assets/icon.ico");
        if ico.is_file() {
            let mut res = winres::WindowsResource::new();
            res.set_icon(ico.to_string_lossy().as_ref());
            res.set("ProductName", "流语");
            res.set("FileDescription", "流语：原生实时离线语音听写助手");
            if let Err(err) = res.compile() {
                println!("cargo:warning=嵌入 Windows 图标资源失败：{}", err);
            }
        }
    }

    // 复制原生推理 DLL 到 target/<profile>/ 目录与 liuyu.exe 同级，实现零 Python 独立运行
    if let Ok(out_dir) = env::var("OUT_DIR") {
        let out_path = PathBuf::from(out_dir);
        // OUT_DIR 形如 target/<profile>/build/<pkg>-<hash>/out -> 上溯 3 层到达 target/<profile>
        if let Some(profile_dir) = out_path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            let vendor_dir = PathBuf::from("vendor/sherpa-onnx");
            for dll in ["sherpa-onnx-c-api.dll", "onnxruntime.dll"] {
                let src = vendor_dir.join(dll);
                let dst = profile_dir.join(dll);
                if src.is_file() {
                    let need_copy = match (fs::metadata(&src), fs::metadata(&dst)) {
                        (Ok(sm), Ok(dm)) => {
                            let size_diff = sm.len() != dm.len();
                            let mtime_newer = match (sm.modified(), dm.modified()) {
                                (Ok(st), Ok(dt)) => st > dt,
                                _ => false,
                            };
                            size_diff || mtime_newer
                        }
                        _ => true,
                    };
                    if need_copy {
                        if let Err(err) = fs::copy(&src, &dst) {
                            println!("cargo:warning=复制原生库 {} 失败：{}", dll, err);
                        }
                    }
                }
            }
        }
    }
}
