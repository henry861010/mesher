# 共用格線的 Quad4 產生器

`generate_rectilinear_mesh_adjust` 適用於有正交外框、孔洞與有限長度 pattern 的平面區域。下圖藍線是必須保留的原段，藍點是固定端點。上排的斜接消除一條狹長帶。下排利用孔洞終止延伸線，左右兩側可以使用不同高度。

![錯位短線與孔洞的全域直切和共線網格比較](images/rectilinear-adjust-comparison.png)

## 呼叫方式

```python
from mesher.mesh2d.generators import generate_rectilinear_mesh_adjust

result = generate_rectilinear_mesh_adjust(
    3.0,
    [[0, 0], [8, 0], [8, 4], [0, 4]],
    pattern_lines=[[[1, 2.1], [3, 2.1]], [[5, 1.9], [7, 1.9]]],
)
assert result.mesh.element_count == 10
assert result.diagnostics["quality"]["maximum_aspect_ratio"] == 2.1

around_hole = generate_rectilinear_mesh_adjust(
    6.0,
    [[0, 0], [12, 0], [12, 8], [0, 8]],
    holes=[[[4, 2], [8, 2], [8, 6], [4, 6]]],
    pattern_lines=[[[1, 4], [3, 4]], [[9, 3.75], [11, 3.75]]],
)
hole_ids = around_hole.hole_outlines[0]
hole_xy = around_hole.mesh.nodes[hole_ids, :2]
assert len(hole_ids) == 6
```

兩個孔的上邊相差 0.1，下例在 `(6, 7)` 和 `(10, 7.1)` 之間形成一條斜邊。關閉斜接時，窄帶將最差長寬比拉高到 40。使用預設值後，最差長寬比約為 1.38，兩個孔各有 4 個邊界節點。

```python
outer = [(0, 0), (16, 0), (16, 10), (0, 10)]
holes = [
    [(3, 3), (6, 3), (6, 7), (3, 7)],
    [(10, 3), (13, 3), (13, 7.1), (10, 7.1)],
]
straight = generate_rectilinear_mesh_adjust(5, outer, holes=holes, max_adjust_angle=0)
adjusted = generate_rectilinear_mesh_adjust(5, outer, holes=holes)
assert (straight.mesh.element_count, adjusted.mesh.element_count) == (17, 13)
assert [len(loop) for loop in adjusted.hole_outlines] == [4, 4]
```

| 參數 | 單位與預設 | 行為 |
|---|---|---|
| `target_edge_size` | 正長度，必填 | 每條最終邊的最大歐氏長度，包含斜邊、pattern 與孔邊。必須大於幾何容差。 |
| `outer_outline`、`holes` | XY 座標，孔預設為空 | 可凹的簡單正交環，可重複首點閉合。孔嚴格位於材料外框內，彼此分離。輸入繞向皆可。 |
| `pattern_lines` | 形狀 `(n, 2, 2)`，預設為空 | 水平或垂直的非零線段。只保留與材料或邊界相交的部分，跨孔原段在兩側分別保留。 |
| `max_adjust_distance` | 非負長度，預設 `None` | 整條連續共用線的最大橫向跨度須嚴格小於此值及目標尺寸。省略時只用目標尺寸。 |
| `max_adjust_angle` | 度，預設約 26.565° | 範圍 `[0, 45)`，自由銜接段可以剛好達到上限。角度或偏移上限設為零，即關閉斜接。 |
| `tolerance` | 長度或 `GeometryTolerance`，預設 0.001 | 所有輸入先共同正規化，每個端點的歐氏位移受此容差限制。正規化完成後鎖定端點和硬段。 |
| `max_elements` | 正整數，預設 1,000,000 | 粗格、尺寸細分與孔邊修正共用同一輸出預算。超出時以 `ValueError` 提供階段與已知下界。 |

## 共線、細分與孔洞

1. 對水平線先量兩段的高度差 `d`，再量左段右端點到右段左端點的水平淨距 `g`。不同高度要有正淨距，且 `atan2(d, g)` 須通過角度門檻。預設角度相當於至少用兩倍於高度差的距離完成斜接。垂直方向交換 X 與 Y。當目標尺寸是 1，高度差 8 的兩段直接分列。
2. 將硬段及垂直於它的端點支撐一起規劃。兩個不同孔的同向邊，或孔邊與鄰近的 pattern，可以在端點之間共用一條斜接格線。斜接段必須落在材料內，且保留沿線的幾何次序。每個孔的完整邊段、轉角、輸入的共線頂點，以及有效 pattern，均保留在正規化後的實體座標上。粗網格的節點取自兩族格線的實際交點。
3. 沿各粗格的對邊追蹤四邊形帶。帶內用最長實際邊決定共同分段數，鄰格共享節點。長約 6.003 的合格銜接段，目標尺寸 4 時至少需要兩段，目標尺寸 7 時可以保留一段。
4. 先計算每個環在尺寸細分後的節點數。以可再分割的帶連接邊界環，沿生成樹修正奇偶。一次跨孔修正能在兩個不同的孔各增加一點。兩方向通過同一格時，同時沿兩方向分割。
5. 在完成尺寸細分與逐環偶數修正後，比較斜接和原走線。影響範圍涵蓋斜接兩側的元素，以及因對邊分割傳遞而改變的格子。合併須使格數及最差長寬比均維持或改善，且至少改善其中一項。多組可行接法競爭同一支撐時，優先選影響範圍內最差長寬比較小者，平手再比較格數、斜率及座標。直線參考可由支撐間距計算，省去建立完整座標乘積的成本。
6. 最終逐段驗證 mesh 邊連續覆蓋每條有效硬段。從成品外露邊重建所有邊界，檢查其所屬輪廓、方向、節點數與所有原始錨點，並驗證面積、尺寸與 Quad4 形狀。

為限制大型孔陣列的比較次數，產生器沿兩軸索引端點與障礙邊。對每個孔邊端點，分開搜尋上、下或左、右的偏移。較遠的可見端點若能降低斜率，仍可與較近的端點競爭。被孔壁阻擋的端點會跳過，搜尋可繼續尋找同一側的其他可行接法。

當直切或部分斜接的參考布局預計超出 `max_elements`，產生器可在受限的粗網格上，從對邊分段數與映射後的幾何算出最終格數及最差長寬比，省去建立超額細網格的記憶體。最後輸出仍受 `max_elements` 限制。上例將預算設成 13 時，直切需要 17 格，斜接後的 13 格仍可成功輸出。

## 結果與診斷

`RectilinearHolesResult` 包含 Z 為零的 `Mesh2D`、順時針的 `outer_outline`、與輸入孔序相同的逆時針 `hole_outlines`。每個環都包含整條邊界上的所有 node ID，首點不重複。後續 adaptive transition 可用這些實際座標作為固定接合介面。

| `diagnostics` 欄位 | 意義 |
|---|---|
| `candidate_comparisons`、`competing_layouts` | 評估過的相鄰支撐合併次數，以及另外實際比較的競爭布局數。 |
| `boundary_candidate_comparisons`、`boundary_intersection_checks` | 孔邊參與的候選配對數，以及篩選材料通道時的線段檢查次數。 |
| `boundary_projection_trials`、`boundary_layout_evaluations`、`boundary_joins` | 嘗試過的孔邊投影數、通過投影進入粗網格建構的孔邊布局數，以及最後保留的斜接數。一次布局可同時評估多個接法。 |
| `layout_evaluations` | 本次呼叫建構粗網格的總次數，含原始 pattern 布局及孔邊布局。 |
| `shared_grid_lines`、`discarded_merges` | 最終採用的格線合併數，及初始 pattern 布局中因格數、品質或幾何檢查而撤回的合併群組數。合併數包含硬段端點產生的橫向格線與孔邊斜接。 |
| `element_count`、`node_count` | 最終元素與節點數。 |
| `quality` | 最短邊、最長邊、最大邊長比 `maximum_aspect_ratio` 與全網格最小角點 `minimum_scaled_jacobian`。長寬比為每格最長邊除以最短邊。 |
| `boundary_node_counts_before`、`boundary_node_counts_after`、`parity_repairs` | 修正前後各環的節點數與使用的帶。環 0 是外框，其餘依孔序編號。 |

## 比較範例與效能報告

從 repo 根目錄執行以下命令。建網只需要 NumPy，繪圖使用 Matplotlib。

```sh
PYTHONPATH=src venv/bin/python examples/rectilinear_mesh_adjust.py --no-show --plot /tmp/adjusted-grid.png
PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_rectilinear_adjust.py --output /tmp/adjusted-benchmark.json
```

上圖錯位線案例由 15 格降為 10 格，最大長寬比由 10 降為 2.1。含孔案例由 32 格降為 26 格，最大長寬比由 8 降為 2.25，孔邊有 6 個節點。圖中左欄採全域直切並移除材料以外的完整格子。

稀疏 benchmark 每列有 50 條水平短線，列數由 10 增至 100。第 `j` 列、第 `i` 段從 `(4i+1+0.004j, 2j+2+0.004i)` 延伸至 `(4i+3+0.004j, 2j+2+0.004i)`。目標邊長為 3，預算為 100,000 格。最大案例直接投影有 50,015,001 格。密集對照則有 2,500 條水平貫穿線與 2,500 條垂直貫穿線，掃描累計必要內部交點，一旦下界超出預算便停止。

2026-11-29 在 macOS 14.6 ARM64、Python 3.13.5、NumPy 2.5.2 量測。每組輸入啟動三個獨立程序。耗時從呼叫公開 API 到完成驗證，峰值 RSS 取三次程序峰值中的最大值，包含 Python、NumPy 與輸入資料。

| 稀疏 pattern 數 | 中位秒數 | 峰值 RSS（MiB） | 候選比較次數 | 最終 Quad4 | 最大長寬比 | 最小 scaled Jacobian |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.0473 | 39.5 | 4,583 | 1,111 | 2.196 | 0.999992 |
| 1,000 | 0.0880 | 44.5 | 9,095 | 2,121 | 2.196 | 0.999992 |
| 2,500 | 0.2317 | 63.0 | 22,619 | 5,151 | 2.488 | 0.999992 |
| 5,000 | 0.4775 | 92.8 | 45,169 | 10,201 | 3.311 | 0.999992 |

各稀疏案例三次輸出的網格雜湊皆一致。5,000 條密集交叉的中位耗時為 0.0638 秒，峰值 RSS 為 43.0 MiB。掃描累計到 102,500 個必要交點時已證明超過 100,000 格的預算，即回報 `stage=mandatory_crossings`。不同模型的競爭接法與必要交點數都會影響時間和記憶體。 [各次量測、網格雜湊與環境](rectilinear-adjust-benchmark.json)

### 5,000 條 pattern 搭配錯位孔陣列

混合案例把外框分成邊長 12 的方格。第 `j` 列、第 `i` 欄的左下角為 `(x, y) = (12i, 12j)`。每格有一個邊長 4 的方孔，左下角為 `(x+3, y+3+0.1*(i%2))`。相鄰孔相距 8，高度相差 0.1。兩組案例的目標邊長都是 4，上限是 1,000,000 個元素。

| 孔數 | 欄 × 列 | 每格的 pattern 偏移量 `v` | 加入額外短線的方格 |
|---:|---:|---|---|
| 400 | 20 × 20 | 1、2、8.5、9.5、10.5、11.5 | `(i+j)%2 == 0` |
| 800 | 40 × 20 | 1、8.5、10.5 | `(i+j)%4 == 0` |

每個偏移量各產生一條水平線 `(x+1, y+v) → (x+11, y+v)` 和一條垂直線 `(x+v, y+1) → (x+v, y+11)`。每案另有 200 條短線 `(x+8, y+7.05) → (x+10, y+7.05)`，高度介於相鄰孔的上邊之間，合計都是 5,000 條 pattern。

```sh
PYTHONPATH=src venv/bin/python benchmarks/mesh2d/benchmark_rectilinear_adjust.py --case mixed --output /tmp/adjusted-holes.json
```

加上 `--baseline-src /path/to/previous/src` 會對同一組輸入量測兩版產生器。每組預設啟動三個獨立程序，記錄從呼叫公開 API 到完成驗證的時間，以及到此為止的程序峰值 RSS。細長格數採用最長邊除以最短邊達 10 的 Quad4 數量，在計時與 RSS 取樣後另行計算。

| 孔數 | 版本 | Quad4 數 | 長寬比 ≥ 10 格數 | 最差長寬比 | 最短邊 | 中位秒數 | 峰值 RSS（MiB） |
|---:|---|---:|---:|---:|---:|---:|---:|
| 400 | 修改前 | 52,050 | 8,359 | 80 | 0.05 | 0.684 | 125.2 |
| 400 | 孔邊參與斜接 | 42,151 | 0 | 8 | 0.5 | 3.568 | 199.7 |
| 800 | 修改前 | 54,073 | 10,259 | 80 | 0.05 | 0.827 | 132.4 |
| 800 | 孔邊參與斜接 | 40,529 | 0 | 8 | 0.5 | 7.874 | 196.3 |

| 孔數 | 候選比較 | 線段檢查 | 試算孔邊投影 | 孔邊粗網格建構 | 含基線的粗網格建構 | 保留斜接 |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 16,244 | 20,732 | 6 | 3 | 4 | 960 |
| 800 | 22,830 | 30,718 | 71 | 1 | 2 | 1,760 |

800 孔案例嘗試了 71 種投影，其中一種通過幾何預檢而進入粗網格建構。兩案最小角點 scaled Jacobian 都是 0.99875，各次輸出雜湊一致。

同批無孔對照的 500 至 5,000 條稀疏 pattern 全部產生與修改前相同的節點及元素雜湊。5,000 條稀疏案的中位耗時由 0.482 秒變為 0.481 秒。5,000 條密集交叉案兩版都在 `mandatory_crossings` 階段超出預算，新版中位耗時 0.063 秒，粗網格建構次數為零。量測環境為 macOS 14.6 ARM64、Python 3.13.5、NumPy 2.5.2。[逐次量測與網格雜湊](rectilinear-adjust-hole-benchmark.json)
