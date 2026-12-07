# LAB 21 · Báo cáo (1 trang)

Nhóm: Bùi Xuân Thành (cá nhân) · Máy: train trên GPU local GTX 1650 4 GB; bước 3–4 trên Colab T4 · Adapter: live do tôi train  
Đường: LogiX · Model: Qwen3-0.6B  
Repo: K5-L3A-Track3-Day21-BuiXuanThanh-2A202603521-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: adapter `n21-lora` (zip): https://drive.google.com/file/d/1nN33hERWkpRl3E0gioWEVLenmBiiOcu9/view?usp=sharing · GGUF: chưa upload (build trên Colab, mất khi runtime đóng; số đo ở `results/export.json`) · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5): đọc code, chạy lệnh, soạn notebook Colab, nháp báo cáo

## 1 · Mask audit

Loss chỉ rơi vào quyết định cuối của dòng: 37 / 1194 token (3.1%), là một `<tool_call>…</tool_call><|im_end|>`.
System prompt, câu người dùng, các lượt trước và mọi tool result chỉ là context (label −100), vì tool result là lời của thế giới chứ không phải của model.
Render cả trajectory một lần thì chỉ 1/4 lượt có prompt inference là prefix của text train, nên mỗi quyết định được tách thành một dòng.

## 2 · Train

Config: r = 16, α = 32, target all-linear, dropout 0.05, lr 2e-4 (cosine, warmup 10), 1 epoch, batch 1 × grad-accum 8, fp16 · rows: 1040 (1058 trajectory → 782 PASS → 727 sau khử trùng; 3.1% token mang loss) · thời gian: 209 phút (GTX 1650, 130 step).
Loss giảm từ 0.646 (step 5) xuống khoảng 0.001–0.004 ở cuối. Loss chỉ đo trên ~3% token có dạng rất cố định, nên loss thấp không cho biết model có chạy đúng cả episode trên task dev chưa thấy; vì vậy kết luận lấy từ bước 3, không từ loss.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.25 | 14207 |
| adapted | zero | 0.90 | 3521 |
| regression: contract còn lại | base → adapted | 0.17 → 0.22 | |

60 dev task mỗi contract, temperature 0.7, mọi run nhãn `live`. Base zero chỉ đạt 0.07, nên baseline cần thắng là few-shot.
Kết luận: trên contract tool, adapter (prompt zero) thắng prompt mạnh nhất của base (few-shot): pass^k 0.25 → 0.90 và token / task giải được giảm khoảng 4 lần (prompt ngắn hơn vì không cần ví dụ, ít lượt hỏng hơn). Lỗi còn lại của adapted là lẻ tẻ (4 lượt không đổi xe, 2 lượt thiếu tin nhắn), trong khi base few-shot hỏng nhiều ở việc không đổi xe (26 lượt) và không huỷ lô (11 lượt).
Không thấy regression trên SQL (0.17 → 0.22), nhưng phần tăng đến từ format chứ không từ SQL đúng hơn: số lượt sai format giảm từ 59 xuống 8, còn số lượt sai kết quả của adapted lại nhiều hơn. Chênh 0.05 là khoảng 3 / 60 task, chưa đủ để nói adapter giúp SQL.

## 4 · Export

| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.87 |
| n21-f16.gguf | 1198 | 0.97 |
| n21-Q8_0.gguf | 639 | 0.97 |
| n21-Q4_K_M.gguf | 397 | 0.93 |

Cùng 30 task dev đầu, k = 3, `llama-server --jinja`, có gửi `enable_thinking=false`. Chat template có nằm trong GGUF và format giữ 1.00 ở cả ba file, nên export không làm hỏng contract. GGUF cao hơn HF (3 / 30 task) không có nghĩa export làm model tốt lên: llama.cpp sampling và seed khác transformers, nên đây là nhiễu. Q4_K_M kém f16 / Q8_0 1 / 30 task.

## 5 · Điều chúng tôi chưa chắc

Chỉ 60 dev task (export: 30), k = 3, một seed train, một lần chạy mỗi cấu hình, nên các chênh nhỏ (regression +0.05, HF vs GGUF, Q4 vs Q8) nằm trong nhiễu. Chạy lại bước 3 trên Colab T4 cho ra đúng cùng số, nhưng train (GTX 1650) và đánh giá (T4) dùng hai máy khác nhau. Dev task được sinh từ cùng blueprint với train nên điểm cao có thể không chuyển sang câu hỏi ngoài phân phối. Chưa chạy many-shot cho base và chưa thử `--no-template-kwargs`.
