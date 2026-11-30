# posture-monitor

雙目立體視覺即時坐姿監測系統的程式。「前作」指前一版的雙視角 2D 系統。
這是 public repo：不要寫比賽名稱、屆別、作品或前作的標題、學校、指導老師，
受試者一律用假名代號（P01…、S01…），不要寫真實代號。

## 文件在另一個 repo

`../posture-monitor-docs`（**private**，程式這邊是 public）。十一份 Markdown：

- **09-現況與待辦.md 是交接文件**，先讀它再動手
- 06-驗證方式與踩過的坑.md 記著每一個踩過的坑與當初的實測數字
- 07-與前作的差異.md 有前作原始碼的逐條佐證

程式與文件一起改的時候**兩邊都要 commit、都要 push**，它們是獨立的 git repo。
文件是 private，所以 public 的 README 不要放指向文件的連結。

## commit

- 訊息用繁體中文，寫清楚為什麼改，不只寫改了什麼
- **不要加 `Co-Authored-By`**，這是使用者明確要求的
- commit 與 push 都可以自己做，不必先問（使用者 2026-11-17 授權）
- 這台實機沒有 GitHub 帳密，push 要從使用者本機的 clone `git fetch` 這台的 commit、確認可 fast-forward 後再 push

## 動手之前

```bash
python -m pytest -q          # 2026-12-01 是 1168 個
python -m pyflakes posture.py src/**/*.py tests/*.py
```

兩個都要過。測試全部用合成資料，不需要相機或 GPU。

## 幾個容易被「修正」回去的刻意設計

- **四個指標一律叫 θ_CA、θ_sym、θ_KA、肩部垂直位移**（θ_KA 是軀幹前傾角，
  2026-11-17 補回，面板第二列有一格），面板、終端機、文件、報告
  全部一致。2026-10-08 之前面板刻意用白話（頭前傾、肩膀高低、肩膀下沉），
  那條規則已經取消，因為報告書用的是符號，而畫面截圖會進報告。
- **面板預設英文**（`--display-lang`，2026-10-08）。有 TTF 字型就走 Pillow，
  英文也一樣,Hershey 的筆畫雖然粗，但 OpenCV 4.x 上它只有 ASCII，Jetson 實測
  θ 變成 theta、± 變成 +-。粗細靠粗體字型補回來（**英文整塊用粗體**，中文不
  整塊加粗，筆畫密了反而難讀），符號補不回來。選英文時不要印「找不到字型，
  改用英文」，那不是退路。
- **下標寫成 `θ_{CA}`**，`TextPainter` 會把它畫成小一級、往下挪的真下標。
  不要改用 Unicode 的小型大寫（ꜱʏᴍ）或下標字母（ₛ）,微軟正黑體整排缺字，
  實測會變成一排豆腐方塊。
- **非 ASCII 能不能畫是問出來的，不是猜的**（`hershey_can_draw`）。OpenCV 5 的
  `putText` 自己會畫 Unicode，4.x 的 Hershey 只有 ASCII。畫不出來時
  `TextPainter` 自己換成 ASCII 寫法（θ→theta、±→+-，表在 `_ASCII_INSTEAD`），
  排版那邊兩側一律寫符號本身。
- **`PostureBaseline` 後來加的欄位一定要有預設值**，`load()` 只檢查沒有預設值的
  欄位。現有的基準檔缺那幾欄，讀不進來的話沒有任何地方補得回來。
- **判定的第三軸（肩高）要 `watch_shoulder_drop()` 打開才生效，第四軸（θ_KA）
  要 `watch_trunk()` 打開才生效**，這樣既有 CSV 重播出來的結果與加這一項之前
  一樣。**θ_KA 用到的頸與髖不要加進 `angle_keypoints()`**：髖常被桌面擋住，
  加了的話 θ_CA、θ_sym 會跟著整幀被略過。
- **`geometry/` 不碰相機、終端機與 argparse**，`view/` 才碰 cv2 與視窗。
  唯一的例外是 `recording.write_frame` 延遲匯入 `view.overlay`，為的是讓快照
  與即時畫面用同一套繪圖。
  「印給人看的文字」不算碰終端機：`live_report.py`、`session_report.py`、
  `cohort_report.py` 都在 geometry 裡，它們回傳字串，由呼叫端決定印在哪。
- **相機這個裝置在 `calibration/device.py`**，不在 `capture.py`。capture 是拍
  標定影像的互動工具，量測只需要 device 那一層，依賴方向是 capture → device。
- **平均值的誤差走批次平均法**（`geometry/uncertainty.py`），不是 `std/√N`。
  相鄰幀的自相關是 0.73，用 `std/√N` 實測低估 2.6 倍。
- **跨受試者的誤差分母是人數不是幀數**（`geometry/cohort.py`），與上一條相反，
  理由寫在該檔案的註解裡。

## 組員來量的時候用 run-plan（2026-11-22）

組員一次只來一小時，正式量測走 `preflight` 再 `run-plan plans/selftest.json --subject <代號>`。
`run-plan` 只是把幾趟 `study` 串起來加當場檢查，**量測方法要與 study 完全相同**：
每一趟的參數由 `geometry/run_plan.trip_argv` 組成、交給同一個 parser，不要另外抄一份預設值。
`study` 本身的行為（量角器可留空、掉線殘段留著接續編號）不要因為 run-plan 而改，
run-plan 要的不同行為都經由 `_study_trip` 的 `check`、`on_camera_lost` 與 `args.require_angles` 傳進去。

### 順序分組與 Kinovea（2026-11-24）

- `plans/selftest.json` 的 `orders.B` 是 B 組順序（趟序與趟內姿勢全反），A 組就是檔案本身的順序。
  **分組由程式分派並登記在 `data/order_groups.csv`，不要改成讓操作者選**（操作者知道受試者是誰）。
  自然坐、取基準後第一段端正坐、趟 1 最後一段端正坐固定不動，`parse_plan` 會擋違規的計畫檔。
- 登記檔放在 `data/` 而不是 `data/sessions/`：`cohort` 會遞迴找所有 CSV。`--subject-groups` 是表4 的
  身高層，順序組別用 `--order-groups`，兩個不能混。
- 接續判斷用「姿勢加側傾目標角度」當段落身分（`tilt-left@10`），因為側傾 A 與 B 的檔名都一樣。
- 自然坐每人每個桌面條件只算第一次（2026-11-26）：`run-plan` 重跑趟 1 時略過它，分析用
  `trips.repeated_naturals` 排除後面的。第一次轉身作廢也不拿第二次頂替。
- `kinovea-pack` 沿用盲評包的匿名化，只收側傾段 `raw/` 原圖；`kinovea` 取 CSV 該幀的**原始**
  `theta_sym_deg`（Kinovea 量的是影像上的絕對角度）。Kinovea 是 2D 影像角度、受透視影響，報告不可寫成 3D 的真值。

## 現在卡在哪

**截止日：2026-12-08 校內口試、12-09 繳件**，建議 12-04 停量凍結數字。這段期間
優先讓實機穩定可量，不要做大改動；改了就要在實機 pull，否則 `preflight` 會擋
（它比對 GitHub 版本）。

1. 姿勢清單已定（2026-10-06）：upright、head-forward、head-back、
   left-shoulder-up、right-shoulder-up，分兩趟跑（頭一趟、肩膀一趟）。
   θ_CA 改成前傾後仰都判。2026-10-06 原本決定**不補**動到肩部垂直位移的條件，
   **2026-11-17 使用者改了這個決定**：姿勢清單將新增軀幹前傾（forward）條件，
   用來驗 θ_KA，它同時會動肩部垂直位移，所以肩高那一軸改由軀幹前傾條件在新
   標定下補上資料。`forward` 排在趟 1；到 2026-11-30 的 8 位受試者，肩高
   有資料（軀幹前傾減同趟端正坐 −15.2 ± 5.1mm，n=8），θ_KA 每一段都有值的幀太少。
   舊標定下 2026-10-01 的 58mm 作廢，報告只能引用新標定資料。θ_KA 的 ±10°
   與肩高的 10mm 兩個判定門檻都是設計值、沒有依據，文件與報告都要照實寫
2. 相機在量測中途掉線過四次，原因沒定。**不是 PhotonVision**：2026-10-06
   確認服務沒在跑還是掉了。一直沒拿到 dmesg，再掉的話第一件事是
   `dmesg | tail -40`。study 現在掉線後會重新找節點、驗證解析度與標定一致，並重量那一段
3. LED／蜂鳴器**先不做**（使用者說那不是重點）。技術上沒有障礙，是排序的
   決定，不是永久排除。細節見 doc 09 第 8 項
