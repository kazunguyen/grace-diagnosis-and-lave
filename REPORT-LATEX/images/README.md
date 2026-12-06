# Hình ảnh khóa luận

**Tiếng Việt** | [English](README.en.md)

[README gốc](../../README.md) · [Mã nguồn các sơ đồ](../diagrams/README.md)

Logo UET (1200 x 1200 px) được tải lên gốc dự án letX với tên `UET_VNU_logo_highres.png`.
Bản sao trong repository: [`REPORT-LATEX/UET_VNU_logo_highres.png`](../UET_VNU_logo_highres.png).

Nguồn tải: https://cdn.haitrieu.com/wp-content/uploads/2021/10/Logo-DH-Cong-Nghe-UET.png
Trang nguồn: https://haitrieu.com/blogs/vector-logo-truong-dai-hoc-cong-nghe-uet/

`cover.tex` gọi ảnh trực tiếp bằng `\includegraphics`. Không dùng `\IfFileExists`, vì trên letX
lệnh này không nhận ra tệp đã tải lên và sẽ luôn rơi về nhánh dự phòng.

## Hình sơ đồ và biểu đồ bổ sung

- Các sơ đồ kiến trúc và luồng xử lý (bao gồm `lave_runtime_sequence.pdf` tương ứng với **Hình 4.2** trong báo cáo PDF) được xuất từ mã nguồn HTML bằng quy trình tại [../diagrams/README.md](../diagrams/README.md).
- Hai biểu đồ định lượng Chương 5 (`ch5_model_comparison.pdf` tương ứng **Hình 5.1** và `ch5_ablation_ci.pdf` tương ứng **Hình 5.2** trong báo cáo PDF) được sinh trực tiếp từ JSON kết quả bằng lệnh:

```bash
python evaluating/plot_figures.py --out-dir REPORT-LATEX/images --formats pdf
```
