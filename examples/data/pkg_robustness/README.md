# 初版雙層幾何壓力案例

要檢查 die 的實際擺放關係，請使用[修正版 20 組封裝平面配置](../pkg_floorplans/README.md)。本目錄保留最初的輸入與網格執行結果，方便重現已觀測到的問題。

| 初版編號 | 封裝佈局複核 |
|---|---|
| 01–04、18、19 | 兩顆相鄰 die 共邊、以靠近邊緣的橋相接，在 IBM 的載具有相似實例。旋轉、局部錯位、多橋與橋間距是測試設計。 |
| 05–08、11–13、17 | 串列、階梯、分支、環、雙島與 4 × 4 陣列用來控制凹角、連通區或內孔。本組資料缺少能逐一對照這些具體擺位的封裝來源。 |
| 09、10 | 橋在三顆或四顆 die 角落的共同投影區。現有資料只驗證矩形相交，缺少對應 PHY 與封裝圖支持這個連接方式。 |
| 14–16、20 | HBM、I/O、CCD 的尺寸或數量有參考資料；資料不足以支持 14 的單側三顆 HBM、15 與 16 的四面落點，或 20 的對角 I/O 擺位。 |

20 份 JSON 可個別輸入 mesher。先看[全案例總覽](overview.png)，再由下表開啟單案。每張單案圖左側是兩層對位投影，右側分別顯示上層與 LSI 層。各案例各自縮放，單案主圖的 x、y 軸等比例。

## 格式與分層

沿用 [package_footprint2.json](../package_footprint2.json) 的扁平格式。每個鍵對應一個軸對齊矩形，依序為 `[xmin, ymin, xmax, ymax]`，單位 µm。圖面座標軸使用 mm。圖中 D1.2、H3、L4 分別對應 `die1-2`、`hbm-3`、`lsi-die-4`。

| 層 | JSON 名稱 | 幾何意義 |
|---|---|---|
| 上層 | `die1-*`、`die2-*`、`hbm-*` | 邏輯 die、I/O 或 chiplet，以及整個 HBM stack 的外形。每個 HBM 以一個矩形表示。 |
| LSI 層 | `lsi-die-*` | 局部矽橋，可在 XY 投影上與多顆上層元件重疊。同層內的矩形均有正間距。 |

## 尺寸與佈局依據

| 來源 | 公開資料 | 這組案例如何採用 |
|---|---|---|
| [Intel 封裝驗證載具，圖 5](https://eps.ieee.org/images/files/enews/Intel_EMIB_and_First_SHIP_Product_EPS_Sept_2023.pdf#page=4) | 25 × 33 mm compute、12 × 8 mm I/O，另含 HBM 與多座橋 | 採用原尺寸或旋轉 90°，並以長邊可容納多個落點的關係設計 04、14、15 等案例。 |
| [AMD Zen 2，Hot Chips 31，第 14 頁](https://old.hotchips.org/hc31/HC31_1.1_AMD_ZEN2.pdf#page=14) | CCD 面積 74 mm²，client 與 server I/O die 面積 125、416 mm²，有中央 I/O 與多顆 CCD 的佈局 | 以等面積矩形 9.25 × 8、12.5 × 10、16 × 26 mm 建模。長寬比為測試假設。16 借用八顆 CCD 配中央 I/O 的數量關係。 |
| [Micron HBM3E 產品資料](https://www.micron.com/about/blog/applications/ai/microns-hbm3e-powering-the-future-of-ai-with-high-bandwidth-memory) | HBM3E stack 的標稱外形為 11 × 11 mm | 14、15、20 的每個 HBM footprint 均採 11 × 11 mm。 |
| [IBM DBHi，ECTC 2021，第 4 頁](https://s3.us.cloud-object-storage.appdomain.cloud/res-files/4278-71stECTC_Presentation_KeijiMatsumoto.pdf#page=4) | 兩顆相鄰晶片下方使用 3.5 × 2.5 mm 矽橋 | 20 案均採此橋尺寸或其 90° 旋轉。09、10 將橋移到多顆 die 的交界，作為多重投影交集測試。 |
| [TSMC CoWoS-L 技術資料](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm) | 局部 LSI 可用於 SoC 對 SoC、chiplet 或 HBM 的連接 | 作為分層與橋接對象的架構依據。 |

所有座標均為合成配置。間距、偏移、橋數及落點按下列測試目的選定。70 µm 與 0.5 µm 的間距或座標粒度也可見於專案的[既有範例](../package_footprint1.json)。案例涵蓋可解析、同層互不接觸的有效輸入。0.5 µm 錯位用於比對近共線座標。

## 逐案檢查

「區／孔」指兩層矩形投影做**平面聯集**後的連通區數與內孔數，用來比對輸入輪廓。這些數字的計算範圍只有元件和橋。上層欄將每個 HBM stack 計為一件。

| 案例與檔案 | 主變因與預期幾何 | 上層／LSI | 區／孔 | 上層尺寸依據 |
|---|---|---:|---:|---|
| **01 水平雙 die 基準** · [JSON](01_aligned_pair.json) · [圖](images/01_aligned_pair.png) | 100 µm 等寬溝槽橫跨兩條對齊的水平邊，核對兩顆 die 各自的邊界與單橋投影。 | 2／1 | 1／0 | Intel |
| **02 旋轉 90° 的雙 die** · [JSON](02_rotated_pair.json) · [圖](images/02_rotated_pair.png) | 將 01 的所有矩形繞原點逆時針旋轉 90°。逆轉換後，面積、邊界與橋接對象應和 01 一致。 | 2／1 | 1／0 | Intel |
| **03 異尺寸、偏心搭接** · [JSON](03_offset_pair.json) · [圖](images/03_offset_pair.png) | 9.25 × 8 mm chiplet 與 12.5 × 10 mm die 錯位，橋中心偏離共用邊中點，需保留上下兩側長短不同的外露邊。 | 2／1 | 1／0 | AMD |
| **04 大面積 die 共用三座橋** · [JSON](04_reticle_pair.json) · [圖](images/04_reticle_pair.png) | 兩顆 25 × 33 mm die 在同一條長接縫上由三座獨立 LSI 連接。核對外框尺度與三個分離的落點。 | 2／3 | 1／2 | Intel |
| **05 四顆串列的非等寬間距** · [JSON](05_unequal_gaps.json) · [圖](images/05_unequal_gaps.png) | 相鄰 die 依序相距 70、225、800 µm。三條溝槽與三座橋應各自保留，中間兩顆 die 都各接兩座橋。 | 4／3 | 1／0 | AMD |
| **06 階梯形串列** · [JSON](06_staircase.json) · [圖](images/06_staircase.png) | 四顆 die 逐顆向上錯開 3 mm，沿途形成三次轉折。短的對向邊仍須各自被對應的橋覆蓋。 | 4／3 | 1／0 | AMD |
| **07 T 形分支** · [JSON](07_tee.json) · [圖](images/07_tee.png) | 中央 tile 左、右、上各接一座橋，底邊外露。檢查兩個凹角及三個方向的連接。 | 4／3 | 1／0 | AMD |
| **08 十字形分支** · [JSON](08_cross.json) · [圖](images/08_cross.png) | 中央 tile 四邊各接一顆周邊 tile。四座橋應分屬不同接縫，四個對角區域保持空白。 | 5／4 | 1／0 | AMD |
| **09 單橋跨三顆 die** · [JSON](09_three_way_bridge.json) · [圖](images/09_three_way_bridge.png) | 一座 LSI 放在 T 字接縫下，左半覆蓋一顆大 die，右半分別覆蓋上下兩顆 I/O die。應得到三個正面積交集。 | 3／1 | 1／0 | Intel、AMD |
| **10 單橋跨四顆 die** · [JSON](10_four_way_bridge.json) · [圖](images/10_four_way_bridge.png) | 中央 LSI 橫跨十字溝槽，在四象限各覆蓋一顆 chiplet。檢查中心附近四個交集與兩條正寬度間隙。 | 4／1 | 1／0 | AMD |
| **11 八顆 chiplet 閉環** · [JSON](11_closed_ring.json) · [圖](images/11_closed_ring.png) | 八顆 tile 以八座橋圍合。兩層 footprint 投影聯集有一個封閉的中央空區，沿環應可回到起點。 | 8／8 | 1／1 | AMD |
| **12 移除頂部 tile 的開環** · [JSON](12_open_ring.json) · [圖](images/12_open_ring.png) | 從 11 移除頂部中央 tile 與相鄰兩座橋。中央空間應通到外部，投影聯集仍為單一連通區。 | 7／6 | 1／0 | AMD |
| **13 兩座分離的橋接模組** · [JSON](13_split_islands.json) · [圖](images/13_split_islands.png) | 兩組雙 die 分別橋接，中間保留 3 mm 空走廊。投影聯集應有兩個連通區，不應跨走廊相連。 | 4／2 | 2／0 | Intel |
| **14 單側三顆 HBM** · [JSON](14_one_sided_hbm.json) · [圖](images/14_one_sided_hbm.png) | 三個 11 × 11 mm HBM 沿 33 mm 長邊排列，兩端略伸出 compute die。三座橋各接一個 HBM。 | 4／3 | 1／0 | Intel、Micron |
| **15 四面異質周邊** · [JSON](15_mixed_perimeter.json) · [圖](images/15_mixed_perimeter.png) | compute 左右各接兩個 HBM，上下各接一顆 I/O。核對四側留白、HBM 與 I/O 的歸層，以及六個不同落點。 | 7／6 | 1／0 | Intel、Micron |
| **16 八顆 CCD 圍繞 I/O die** · [JSON](16_eight_spokes.json) · [圖](images/16_eight_spokes.png) | 416 mm² 中心 die 每側連兩顆 74 mm² chiplet。檢查八條連接全數終止於同一中心 die，周邊之間沒有橋。 | 9／8 | 1／0 | AMD |
| **17 4 × 4 規則陣列** · [JSON](17_dense_grid.json) · [圖](images/17_dense_grid.png) | 每對水平或垂直鄰居各有一座橋。保留 16 顆 tile、24 座橋及 9 個投影封閉空區，可用數量抓漏件或誤合併。 | 16／24 | 1／9 | AMD |
| **18 LSI 層的窄縫** · [JSON](18_close_bridges.json) · [圖](images/18_close_bridges.png) | 兩座平行橋跨越同一對 die，橋之間只有 80 µm。上層仍有兩顆 die，下層應保留兩座橋及中間的窄縫。 | 2／2 | 1／1 | Intel |
| **19 近共線的 0.5 µm 錯位** · [JSON](19_submicron_offset.json) · [圖](images/19_submicron_offset.png) | 沿用 01 的橋與左 die，只將右 die 上移 0.5 µm。上下外緣應各留下相同錯位，兩個橋接對象不變。 | 2／1 | 1／0 | Intel |
| **20 雙 compute 與異質周邊** · [JSON](20_dual_compute.json) · [圖](images/20_dual_compute.png) | 中央兩顆大 die 共用兩座橋，外側四顆 HBM 各有一座橋，兩顆 I/O 放在相反端。檢查長接縫上的多橋與不對稱外輪廓。 | 8／8 | 1／1 | Intel、AMD、Micron |

## mm2_optimize_v2 實跑基準

2026-12-02，以當時的本機工作樹（HEAD `35b7e0c`，含既有的未提交變更）逐案執行 `mm2_optimize_v2.main()`，使用 `--no-show` 與範例預設參數。先固定案例幾何，再執行網格生成。每份 JSON 都通過矩形正面積、同層間距、各 LSI 的預期上層交集、投影區／孔數與既有輸入讀取函式的檢查。

17 案完成網格生成，其中每案都有元素的 Gauss Jacobian ratio 低於範例門檻 0.4。16、19、20 拋出 `QuadLayerError`。01 與 02 的幾何只差 90° 旋轉，兩者的最低 ratio 相同，Quad4 數量相差 2。下表保留本次觀測值供後續版本比較。

| 案例 | Quad4 元素 | 最低 Gauss Jacobian ratio | ratio < 0.4 的元素數 | 執行結果 |
|---|---:|---:|---:|---|
| 01 | 3,837 | 0.343610 | 2 | 產生網格 |
| 02 | 3,839 | 0.343610 | 2 | 產生網格 |
| 03 | 5,209 | 0.339710 | 6 | 產生網格 |
| 04 | 7,560 | 0.339710 | 4 | 產生網格 |
| 05 | 7,102 | 0.343610 | 2 | 產生網格 |
| 06 | 11,383 | 0.339710 | 10 | 產生網格 |
| 07 | 11,762 | 0.339710 | 10 | 產生網格 |
| 08 | 17,338 | 0.339710 | 12 | 產生網格 |
| 09 | 10,234 | 0.339710 | 7 | 產生網格 |
| 10 | 9,276 | 0.339710 | 11 | 產生網格 |
| 11 | 22,767 | 0.339710 | 28 | 產生網格 |
| 12 | 17,329 | 0.339710 | 22 | 產生網格 |
| 13 | 8,284 | 0.339710 | 7 | 產生網格 |
| 14 | 15,157 | 0.339710 | 14 | 產生網格 |
| 15 | 21,371 | 0.339710 | 25 | 產生網格 |
| **16** | — | — | — | `unmeshable_contact` · no conforming gap-only join for the colliding fronts |
| 17 | 42,972 | 0.339710 | 51 | 產生網格 |
| 18 | 3,947 | 0.343610 | 2 | 產生網格 |
| **19** | — | — | — | `topology_change` · boundaries intersect, touch, or lie within tolerance |
| **20** | — | — | — | `unmeshable_contact` · no conforming gap-only join for the colliding fronts |

### 2026-12-03 重跑與失敗定位

在本機工作樹（HEAD `35b7e0c`，含未提交變更）以獨立 Python 程序逐案執行下方指令，使用預設 adapter 層尺寸 25、125、500、1000 µm。20 案的狀態、成功案例的 Quad4 數、最低 Gauss Jacobian ratio 與低於 0.4 的元素數均與上表一致。01–15、17、18 完成，共產生 219,367 個 Quad4，其中 215 個低於 0.4。範例會回報這些元素，程序仍正常結束。

三個失敗案例各再跑一次，均重現同一例外。下列邊界編號取自 `QuadLayerError.context`，座標單位為 µm。

| 案例 | 失敗階段 | 實際觀測 |
|---|---|---|
| 16 · 八顆 CCD 圍繞 I/O die | `contact_repair`，第 4 層（1000 µm） | 邊界 27、30 的網格前緣在 (8712.5, 12500) 發生碰撞。5 個固定邊界的接合候選都無法用合格 Quad4 填滿間隙，回報 `unmeshable_contact`。其中一個候選的最大邊長比為 36.276，上限為 10。 |
| 19 · 右側 die 上移 0.5 µm | `input_validation`，尚未開始長層 | 角點種子網格的邊界 2、3 在 (−25, −3974.5) 共用端點，觸發 `topology_change`。可用成功的 01 對照種子輪廓，兩案只差右側 die 的垂直偏移。 |
| 20 · 雙 compute 與異質周邊 | `contact_repair`，第 3 層（500 µm） | 邊界 5、6 的網格前緣在 (−16575, −100) 發生碰撞。唯一的固定邊界接合候選被拒絕，最大邊長比 10.1119 超過上限 10，回報 `unmeshable_contact`。 |

案例 16 與 20 的圖中保留了遭拒接合候選的實際 Quad4，可直接比較最長邊與最短邊。案例 19 的圖則放大了種子邊界接觸的位置與共邊上的節點。[16 接合候選](images/16_failure.png) · [19 種子邊界](images/19_failure.png) · [20 接合候選](images/20_failure.png)

### 接合邊長比改為評分後的重跑（2026-12-03）

以相同輸入與預設參數重跑 20 案，19 案產生完整網格，只有 19 在建立第一層 adapter 之前失敗。原先成功的 17 案，其元素數、最低 Gauss Jacobian ratio 與低於 0.4 的元素數均與上表一致。

| 案例 | Quad4 元素 | 最低 Gauss Jacobian ratio | ratio < 0.4 的元素數 | 原碰撞位置的接合結果 |
|---|---:|---:|---:|---|
| 16 | 23,702 | 0.339710 | 42 | 舊規則下，5 個候選都回報最大邊長比 36.276；新規則接受有效的接合，完成第 4 層。 |
| 20 | 23,182 | 0.339710 | 43 | 接合元素的最大邊長比 10.1119；新規則接受並完成後續各層。 |

**19 的 fine mesh 是怎麼切的？** 右側 die 上移 0.5 µm 後，接縫下方的角點細化區呈階梯狀。`get_mm2_control_area` 用兩個相鄰矩形描述這片連通區，範例對每個矩形各呼叫一次 `generate_rectilinear_mesh(5, …)`。5 µm 是最大邊長，各矩形沿 y 保留兩端、等距分段。

| 控制矩形 | x 範圍（µm） | y 範圍（µm） | y 分段 | 從頂端往下的第一個節點 y（µm） |
|---|---|---|---|---:|
| 左 | −75 至 −25 | −4025 至 −3974.5 | 50.5 ÷ 11 ≈ 4.5909 µm | −3979.0909 |
| 右 | −25 至 75 | −4024.5 至 −3974.5 | 50 ÷ 10 = 5 µm | −3979.5 |

兩側在 x = −25 的共邊頂端重合，下一個節點就相差約 0.4091 µm。`equivalence` 可合併重合節點，這條共邊仍有兩套分點。adapter 驗證種子網格時因輪廓接觸而回報 `topology_change`。未偏移的 01 在同一位置只有一個高 50 µm 的控制矩形。

### 重現單案

在 repository 根目錄執行下列指令。將命令列中的 JSON 路徑換成任一案例即可重跑。這個用法在該次 Python 程序中指定範例的輸入檔。

```sh
PYTHONPATH=src:examples venv/bin/python - examples/data/pkg_robustness/19_submicron_offset.json --no-show <<'PYTHON'
import sys
from pathlib import Path
import mm2_optimize_v2 as example

example.v1.JSON_PATH = Path(sys.argv.pop(1))
example.main()
PYTHON
```
