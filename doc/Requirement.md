1. **Tìm hiểu và tài liệu hóa về Vision Grid Transformer (VGT)**

   * Nghiên cứu trên internet về model open-source **Vision Grid Transformer (VGT)**: kiến trúc, cách fine-tune, input/output.
   * Kết hợp tham khảo thêm nội dung trong file **`doc/VGT.md`**.

2. **Phân tích dataset**
   * Đọc file **`doc/Data_Description.md`** mô tả dataset.

3. **Phân tích cấu hình**

   * Đọc file **`config.yml`** để hiểu các tham số cấu hình và có thể bổ sung thêm các cấu hình cần thiết nếu còn thiếu (batch size, learning rate, optimizer, số epoch, v.v.)
   * Comment ý nghĩa của từng cấu hình trong tiến trình huấn luyện.

4. **Triển khai huấn luyện (fine-tune) Vision Grid Transformer (VGT)**

   * Viết code fine-tune model **VGT** với các yêu cầu sau:
     * Sử dụng mọi cấu hình ở trong file **`config.yml`**
     * Lưu **checkpoint mỗi 5 epoch** và **best model**.
     * Logging progress chi tiết và chuyên nghiệp:
       * Sử dụng **Rich** để hiển thị tiến trình, bảng kết quả, thanh progress.
       * Ghi log đầy đủ vào thư mục **`log/`**.
     * Theo dõi metrics qua **Weights & Biases (wandb)**.
   * Đảm bảo code rõ ràng, clean, ngắn gọn, dễ tái sử dụng, có cấu trúc tốt.
