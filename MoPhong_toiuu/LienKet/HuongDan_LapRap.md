# Bộ liên kết servo – tấm origami (bản gọn H = 30, yg = 24)

Đơn vị mm. Gốc tọa độ: z = 0 là mặt giữa tấm gấp, tấm giữa nằm trong |x| ≤ 30,0 và |y| ≤ 4,93; trục tang song song trục x.
Mô hình dựng bằng `lien_ket_blender.py`, sửa tham số ở đầu file rồi chạy lại để xuất STL mới.

## Chi tiết in 3D

| File | Vai trò | Hướng in | PLA 100 % |
|---|---|---|---|
| `01_kep_tren_gan.stl` | Nửa trên tấm giữa (0,8 mm) + gân + khối bắt vỏ + 2 lưỡi chặn CC 8° | Úp, mặt khối gân (z = 27) xuống bàn | 17 g |
| `02_kep_duoi.stl` | Nửa dưới tấm giữa (0,8 mm) + 4 lưỡi chặn CI 5° + 3 lỗ vít đầu chìm | Mặt có lỗ chìm xuống bàn | 1,3 g |
| `03_vo_hop.stl` | Vỏ 77,5 × 81 × 32: cửa sổ cáp, 2 cặp má con lăn, vách đỡ servo, 4 trụ bắt nắp | Đáy xuống bàn (má con lăn nhô 2 mm dưới đáy: cần support nhỏ) | 52 g |
| `04_nap_bich.stl` | Nắp dày 5 + lỗ mặt bích ISO 9409 PCD 50 (4×M6) và PCD 31,5 (4×M5), đầu chìm từ dưới | Mặt trên xuống bàn | 36 g |
| `05_tang_cuon.stl` | Tang 2 rãnh, bán kính tâm cáp 10, hốc định tâm horn Ø21,4 | Mặt horn (x = +4,5) xuống bàn | 3,5 g |

Nên in PETG hoặc PLA, 3–4 lớp vỏ, độ đặc 40 % trở lên; riêng ① và ⑤ dùng độ đặc 100 % vì chịu lực cáp. Mặt nửa tấm giữa của ① và ② chỉ dày 0,8 mm, nên in lớp 0,1–0,2 mm.

## Vật tư mua

| Món | Số lượng | Ghi chú |
|---|---|---|
| Servo MG996R (hoặc DS3218) | 1 | Cần ≥ 145° hành trình. **Đo lại thân, tai, vị trí trục**: tham số `SV_*` trong script |
| Horn tròn đi kèm servo | 1 | Đo đường kính và vòng lỗ, sửa `HORN_D`, `HORN_PCD` |
| Ổ bi 603ZZ (3 × 9 × 5) | 2 | Con lăn dẫn cáp |
| Vít M3 × 16 + đai ốc + 2 long đền | 2 bộ | Trục con lăn |
| Vít M3 × 10 + đai ốc | 4 | Tai servo vào vách |
| Đai ốc cấy nóng M3 (Ø4, dài 5–6) | 8 | 4 vào khối gân ①, 4 vào trụ vỏ ③ |
| Vít M3 × 8 | 4 | Đáy vỏ xuống khối gân (từ trong vỏ) |
| Vít M3 × 10 | 4 | Nắp vào vỏ |
| Vít tự ren M2 × 12 đầu chìm | 3 | Kẹp ② + màng TPU + ① |
| Vít tự ren M2 × 4 | 4 + 2 | 4 bắt horn vào tang, 2 kẹp đầu cáp trên mặt tang |
| Dây PE bện Ø0,5 (≥ 20 kg) | 2 đoạn × 150 | Cáp kéo |
| Vít mặt bích M6 hoặc M5 đầu chìm | 4 | Theo mặt bích tay máy |

## Thứ tự lắp

1. **Kẹp tấm giữa:** đặt màng TPU (đã đục 3 lỗ Ø2 tại x = 0, ±18 trên đường y = 0) giữa ② và ①, bắt 3 vít M2 × 12 từ dưới lên. Bỏ hai nửa tấm giữa cứng của tấm gấp vì ① và ② thay thế chúng.
2. **Kiểm tra chặn:** thả tay, hình thang phải tựa lên 4 lưỡi CI ở khoảng 5° (gập lên), đốt gốc tựa lên 2 lưỡi CC ở khoảng 8° (gập xuống). Không cần lưỡi chặn CI, CC trên tấm gấp nữa; chặn BB vẫn giữ trên tấm.
3. **Cấy đai ốc nóng:** 4 cái vào mặt trên khối gân ①, 4 cái vào đỉnh trụ vỏ ③.
4. **Con lăn:** lắp 603ZZ vào mỗi cặp má, mỗi bên một long đền, trục M3 × 16 xuyên qua.
5. **Tang:** bắt horn vào mặt tang bằng 4 vít M2 × 4 (từ mặt ngoài tang, qua lỗ có hốc đầu vít).
6. **Servo:** luồn servo từ phía +x qua lỗ vách, đầu trục quay về phía −x, bắt 4 vít M3 × 10 qua tai. Chưa lắp tang lên trục.
7. **Đặt vỏ lên khối gân:** bắt 4 vít M3 × 8 từ trong vỏ xuống.
8. **Cáp:** buộc mỗi dây vào lỗ giữa cạnh E–E′ (lỗ Ø1,2 cách mép 2,5 mm, nút thắt + giọt keo phía dưới). Luồn dây từ dưới lên qua cửa sổ đáy, vòng **trên** con lăn, rồi vào tang:
   - **Nhánh +y:** vào rãnh phía mặt ngoài tang, đi vào **đỉnh** tang.
   - **Nhánh −y:** vào rãnh phía horn, đi vào **đáy** tang.
   Mỗi dây luồn qua lỗ chéo trong rãnh ra mặt ngoài tang, rồi kẹp dưới vít M2 + long đền.
9. **Căn vị trí chờ:** cho servo về góc chờ, ấn tang lên trục và bắt vít horn qua lỗ Ø7 giữa tang. Kéo từng dây vừa căng, lúc tấm vẫn tựa trên các lưỡi chặn, rồi siết vít kẹp. Hai nhánh phải căng đều, nếu không hai ngón sẽ lệch nhau.
10. Bắt nắp vào mặt bích tay máy trước (vít đầu chìm từ dưới nắp), rồi bắt vỏ lên nắp bằng 4 vít M3 từ trên.

## Điều khiển servo

- **Chiều đóng:** nhìn từ mặt ngoài tang (phía −x), tang quay **cùng chiều kim đồng hồ** để khép ngón.
- **Góc từ vị trí chờ:**

| Trạng thái | Góc servo |
|---|---|
| Khép hết | 135° |
| Ôm D = 80 | khoảng 76° |
| Ôm D = 60 | khoảng 98° |
| Ôm D = 40 | khoảng 128° |

  Góc chờ là 8,6° kể từ lúc tấm phẳng; bảng trên đã trừ góc này.
- **Mô-men xoắn:** mô-men tại trục bằng 2 × T × 10 mm. Lực cáp T = 10 N cần 0,2 N·m (khoảng 2 kg·cm). Nếu độ cứng nếp k = 10 N·mm/rad thì cần gấp đôi. MG996R đủ, dư khoảng 4 lần.

## Kết quả kiểm tra (`kiemtra_lien_ket.py`, tấm dày 2 mm, mọi tư thế từ vị trí chờ tới khép hết và ôm D = 40–80)

| Cặp | Khe hở nhỏ nhất |
|---|---|
| Tấm gấp – vỏ hộp ③ | 1,6 mm (lúc khép hết) |
| Tấm gấp – nắp ④, tang ⑤ | ≥ 19 mm |
| Tấm gấp – kẹp ①, ② | 0 tại lưỡi chặn ở vị trí chờ (đúng thiết kế); cách xa bản lề trên 3 mm thì ≥ 0,3 mm từ s = 6 |
| Cáp – vỏ ③ (mép cửa sổ) | 1,9 mm |
| Cáp – kẹp ① | 7,3 mm |
| Cáp – vành tang ngoài vùng rãnh | 0,6 mm |

- **Chặn một chiều:** với tấm tự do, từ s = 3 mm trở đi góc CI không nhỏ hơn 5,3° và CC không nhỏ hơn 8,2°. Vì vậy lưỡi chặn chỉ đỡ tấm ở vị trí chờ, không cản hành trình.
- **Gần bản lề:** sát bản lề CI, khe giữa hai mặt vát còn khoảng 0,2 mm khi hình thang gập tới 75°. Khe này do góc vát quyết định, không phụ thuộc kẹp.

## Chưa kiểm tra
- **Kích thước servo và horn** lấy theo bản vẽ MG996R phổ biến. Servo thật cần đo lại trước khi in vỏ và tang.
- **Độ bền** của gân, đáy vỏ và tai servo chưa tính bằng phần tử hữu hạn. Lực cáp tối đa khoảng 2 × 10 N nên tải thấp, nhưng gân là chỗ yếu nhất.
- **Mặt bích** là chuẩn ISO 9409 PCD 50 / 31,5. Cần đối chiếu với tay máy thật.
- **Mạch điều khiển** chỉ có chỗ trống (x < −7) và lỗ luồn dây; chưa có giá bắt.
