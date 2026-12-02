# 封裝平面配置測試集

[20 案總覽](overview.png) · [專案原始 footprint](../package_footprint1.json) · [前一版幾何壓力案例](../pkg_robustness/README.md)

先看 13 與 20。13 依公開的雙 compute、雙側 HBM 排列建模。20 直接保留專案範例的全部 20 個上層元件外框，可逐項核對座標。各圖依序顯示上層、雙層對位與 LSI 層。中圖的棕色虛線是埋在下方的 LSI 投影。

## 排列與尺寸的依據

| 案例 | 可對照的位置關係 | 建模假設與尺寸（mm） |
|---|---|---|
| 01–03 | IBM DBHi 展示兩顆相鄰晶片，下方一座 3.5 × 2.5 矽橋跨過接縫。[IBM ECTC，第 4 頁](https://s3.us.cloud-object-storage.appdomain.cloud/res-files/4278-71stECTC_Presentation_KeijiMatsumoto.pdf#page=4) | 沿用共邊配置，模型的 LSI 放大至 10 × 5.1。兩顆上層矩形均為 8 × 9.25，面積對應 74 mm² 等級 chiplet；長寬和 100 µm 接縫為測試值。[AMD Hot Chips，第 14 頁](https://old.hotchips.org/hc31/HC31_1.1_AMD_ZEN2.pdf#page=14) |
| 04–07 | Intel 模組化 Xeon 的頂視圖將 1、2 或 3 顆 compute 排在兩顆端部 I/O 之間。[Intel Hot Chips，Modular SoC Architecture，第 5 頁](https://hc2023.hotchips.org/assets/program/conference/day1/Platforms/HC2023.Intel.Gianos.v7.pdf#page=5) | 模型將每顆 compute 設為 24 × 12、每顆 I/O 設為 24 × 6。端部 I/O 接縫各有兩座 10.4 × 7.8 的橋，compute 相鄰時共用一座 19.2 × 8.4 的橋。這些尺寸與落點是本測試的選值。 |
| 08–11 | Sapphire Rapids 以四顆 tile 合成處理器。Intel 公開的 XCC 與 HBM 版本分別有 10 與 14 座橋，HBM 版多四個 stack。[Intel EMIB 資料，第 34 頁](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf#page=34) · [Intel floorplan](https://download.intel.com/newsroom/2021/client-computing/intel-architecture-day-2021-presentation.pdf#page=117) | 每顆以 20 × 20 近似公開的約 400 mm²。每對相鄰 tile 配一座 24 × 9.1 或 12 × 19.9 的大橋。11 的四顆外側 HBM 各另接一座 10.6 × 9.8 的橋。此處由公開資料取上層排列，另訂大橋數量與位置。 |
| 12–16 | MI200 的圖 1b 可辨認並排的兩顆 GCD，HBM 沿兩側記憶體介面成列。12 取其中一組；13–16 保留兩組，每顆 compute 對四顆 HBM。[AMD CDNA 2，第 4 頁圖 1b](https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/white-papers/amd-cdna2-white-paper.pdf#page=4) | compute 的 25 × 30 取大型 compute die 的量級，HBM 用 11 × 11 標稱外形。借用 MI200 的連接排列，HBM 接縫各配置一座 10 × 10.6 的 LSI，雙 compute 接縫另設兩座 32 × 12.5 的 LSI。記憶體尺寸借自 HBM3E。[Intel 測試載具的 25 × 33 mm compute](https://eps.ieee.org/images/files/enews/Intel_EMIB_and_First_SHIP_Product_EPS_Sept_2023.pdf#page=4) · [Micron HBM 外形](https://www.micron.com/about/blog/applications/ai/microns-hbm3e-powering-the-future-of-ai-with-high-bandwidth-memory) |
| 17–20 | 直接取專案範例中的中央 die1、兩側 HBM 列與端部 die2、die3；上層保留所選元件的原始座標。[package_footprint1.json](../package_footprint1.json) | 保留原範例中覆蓋 HBM 的 13.7 × 9.35 LSI。放大其餘接縫上的 LSI，compute 對 compute 為 22.4 × 20，compute 對 die2 為 20 × 7.5，die2 對 die3 為 10.7 × 7.05。HBM 每顆用一個 stack 外框代表。 |

## LSI 面積的比較方式

本組將「半顆到一顆 die」解讀成平面面積。每座 LSI 的比值為 **LSI 完整面積 ÷ 所連兩個上層元件中較小者的面積**。若兩端為 compute 與 HBM，就以 HBM stack 的外框作分母。重疊面積只用來辨認兩個落點。137 座 LSI 的比值介於 **53.3% 至 91.8%**。

兩份專案範例中，`lsi-die-1` 的 128.095 mm² 為 `hbm-1` 的 91.8%，相對另一端的大 compute 則是 15.3%。原例也有較窄的 compute 對 compute 橋，例如 `lsi-die-15` 只有單顆 compute 面積的 6.8%。半顆到一顆是這組測試的尺寸條件。公開資料提供上層排列參考，實際 PHY、bump、製程間距與散熱仍需依製程資料驗證。[範例 1](../package_footprint1.json) · [範例 2](../package_footprint2.json) · [13 號放大前後對照](images/13_lsi_comparison.png)

## 逐案檢查與實跑

輸入格式為 `名稱: [xmin, ymin, xmax, ymax]`，座標用 µm。`lsi-die-*` 獨立成一層；`die1-*`、`die2-*`、`die3-*`、`hbm-*` 都在同一上層。檢查包含同層矩形互不接觸、每座 LSI 僅與指定兩顆元件產生正面積交集、兩落點有正長度的相對邊段，以及所有元件均接入同一橋接網路。

下表記錄 2026-12-02 在現有工作樹（HEAD `35b7e0c`，含本機既有變更）執行 `mm2_optimize_v2 --no-show` 的結果。「低品質數」依範例的 Gauss Jacobian ratio < 0.4 門檻計算。

| 案例 | 測試變因 | 上層／LSI | LSI 面積比 | 網格生成或錯誤碼 | 最低 ratio／低品質數 |
|---|---|---:|---:|---|---:|
| **01 雙 die 共邊** · [JSON](01_adjacent_dies.json) · [圖](images/01_adjacent_dies.png) | 以 100 µm 接縫、單橋連兩顆晶片為基準。 | 2／1 | 68.9% | 3,774 Quad4 | 0.343610／2 |
| **02 相鄰邊微量錯位** · [JSON](02_edge_offset.json) · [圖](images/02_edge_offset.png) | 只將右 die 上移 0.5 µm，檢查上、下外邊近共線時，兩個投影落點是否保留。 | 2／1 | 68.9% | `topology_change` | — |
| **03 介面沿共用邊偏移** · [JSON](03_port_offset.json) · [圖](images/03_port_offset.png) | 相對 01 僅將橋沿共用邊上移 2 mm，測試不等長外露邊。 | 2／1 | 68.9% | 3,758 Quad4 | 0.343610／2 |
| **04 單 compute 與兩端 I/O** · [JSON](04_single_compute.json) · [圖](images/04_single_compute.png) | 上下兩條平行接縫，兩個端點 I/O 各有兩座橋。 | 3／4 | 56.3% | 6,512 Quad4 | 0.416036／0 |
| **05 雙 compute 與兩端 I/O** · [JSON](05_two_compute.json) · [圖](images/05_two_compute.png) | 增加 compute 對 compute 的內接縫，與外側 compute 對 I/O 介面並存。 | 4／5 | 56.0%–56.3% | 8,718 Quad4 | 0.416036／0 |
| **06 三 compute 與兩端 I/O** · [JSON](06_three_compute.json) · [圖](images/06_three_compute.png) | 三顆等寬 compute 的四條連續接縫，端部各兩座 LSI，內側接縫各一座。 | 5／6 | 56.0%–56.3% | 10,872 Quad4 | 0.416036／0 |
| **07 相同三 compute、不同接縫寬** · [JSON](07_graded_channels.json) · [圖](images/07_graded_channels.png) | 相對 06 只改相鄰間距，由下至上為 70、130、225、300 µm。 | 5／6 | 56.0%–56.3% | 10,582 Quad4 | 0.343610／13 |
| **08 四 tile 與四座大 LSI** · [JSON](08_four_tiles.json) · [圖](images/08_four_tiles.png) | 2 × 2 陣列每對相鄰 tile 共用一座 LSI。四座大矩形同層分離，保留四對連接。 | 4／4 | 54.6%–59.7% | 11,022 Quad4 | 0.416036／0 |
| **09 四 tile 的方向性間距** · [JSON](09_anisotropic_gaps.json) · [圖](images/09_anisotropic_gaps.png) | 相對 08 只將上下列距增至 300 µm，左右列距仍為 150 µm。 | 4／4 | 54.6%–59.7% | 9,807 Quad4 | 0.343610／13 |
| **10 相鄰 LSI 保留窄縫** · [JSON](10_bridge_pair.json) · [圖](images/10_bridge_pair.png) | 相對 08 只將上方連接左右 tile 的 LSI 向中心移動 0.7 mm，與兩側 LSI 的最近邊距縮為 150 µm。 | 4／4 | 54.6%–59.7% | 11,035 Quad4 | 0.416036／0 |
| **11 四 tile 各接一個 HBM** · [JSON](11_four_tiles_hbm.json) · [圖](images/11_four_tiles_hbm.png) | 外側各加入一個 HBM，每顆對一個 tile。四個 tile 之間四座橋，加上四座 HBM 橋共八座。 | 8／8 | 54.6%–85.9% | 21,114 Quad4 | 0.380214／8 |
| **12 單 compute 與四顆 HBM** · [JSON](12_four_hbm.json) · [圖](images/12_four_hbm.png) | 單一 compute 上下各有兩顆 HBM，每一顆都有獨立的邊緣連接。 | 5／4 | 87.6% | `unmeshable_contact` | — |
| **13 雙 compute 與八顆 HBM** · [JSON](13_eight_hbm.json) · [圖](images/13_eight_hbm.png) | 兩顆 compute 並排，上下各一列四顆 HBM。檢查八組記憶體介面與兩條中央橋。 | 10／10 | 53.3%–87.6% | `unmeshable_contact` | — |
| **14 上排 HBM 水平錯位** · [JSON](14_hbm_row_offset.json) · [圖](images/14_hbm_row_offset.png) | 相對 13 只讓上排 HBM 及其橋沿 x 方向移 0.3 mm。檢查四條不再與下排共線的邊界。 | 10／10 | 53.3%–87.6% | `unmeshable_contact` | — |
| **15 同列記憶體間距加大** · [JSON](15_wide_memory_pitch.json) · [圖](images/15_wide_memory_pitch.png) | 相對 13 把每對 HBM 的中心距由 11.2 增至 11.9 mm，橋跟隨記憶體介面；compute 不動。 | 10／10 | 53.3%–87.6% | `unmeshable_contact` | — |
| **16 雙 compute 窄接縫** · [JSON](16_tight_compute_seam.json) · [圖](images/16_tight_compute_seam.png) | 相對 13 僅將兩個 compute/HBM 群之間的間距由 200 縮至 80 µm；群內排列不變。 | 10／10 | 53.3%–87.6% | `unmeshable_contact` | — |
| **17 單 compute 與兩側 HBM 列** · [JSON](17_side_banks.json) · [圖](images/17_side_banks.png) | 從專案範例取上半部的 compute 與六顆 HBM。檢查大面積 LSI 在 HBM 與 compute 下方不對稱的覆蓋。 | 7／6 | 91.8% | 16,073 Quad4 | 0.343610／8 |
| **18 端部增設三顆 die** · [JSON](18_end_tile.json) · [圖](images/18_end_tile.png) | 相對 17 加入端部 die2 與左右 die3，測試由側邊 HBM 轉入端部的外輪廓。 | 10／9 | 67.0%–91.8% | 27,519 Quad4 | 0.343610／18 |
| **19 雙 compute 與十二顆 HBM** · [JSON](19_twelve_hbm.json) · [圖](images/19_twelve_hbm.png) | 兩列 compute 共用中央長橋，左右兩側各有六顆 HBM，上下各一顆 die2。 | 16／15 | 53.4%–91.8% | 37,273 Quad4 | 0.343610／29 |
| **20 完整專案上層外形** · [JSON](20_full_perimeter.json) · [圖](images/20_full_perimeter.png) | 相對 19 還原四顆角落 die3。上層所有外框及座標與專案範例的頂層元件完全一致。 | 20／19 | 53.4%–91.8% | 53,065 Quad4 | 0.315628／42 |

### 重現單案

從 repository 根目錄執行，命令中的 JSON 路徑可換成任一案例。

```sh
PYTHONPATH=src:examples venv/bin/python - examples/data/pkg_floorplans/13_eight_hbm.json --no-show <<'PYTHON'
import sys
from pathlib import Path
import mm2_optimize_v2 as example

example.v1.JSON_PATH = Path(sys.argv.pop(1))
example.main()
PYTHON
```
