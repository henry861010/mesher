# Full adapter mesh 交接：小於容差的餘隙與角點接觸

2026-12-02 在 `feature/adapter` 重現。基準 commit 是 `35b7e0c`，下表使用含未提交 sweep 修正的工作樹。接手時先執行 `git status --short`，確認是否已有 `test_swept_tips_share_a_single_node`。案例只用合成 Quad4，可從公開入口 `generate_full_adaptive_mesh` 執行。

原始問題是等長平行邊相向外擴，以及兩個錯位角點外擴後才出現投影重疊。工作樹已有對應的矩形與角點延伸補區測試。以下記錄這次修正後仍可重現的兩個邊界情況。[既有整合測試](../../tests/unit/mesh2d/test_join_integration.py)

## A．兩個前緣之間仍有小於容差的正間隙

兩個 seed 都是邊長 2 的方塊，第二塊相對第一塊平移 `(x, 4)`。原本的垂直間隙為 2。這組案例每側前進 `layer_size / 2`，所以 `layer_size=1.9995` 時還有 `0.0005` 的間隙，小於指定容差 `0.001`。對齊與錯位都會走到全域填網，再因兩個邊界過近而失敗。

| 腳本標籤 | x / layer_size | 工作樹結果 |
| --- | --- | --- |
| `A1` | 0 / 1.9995 | `global_meshing_failed`，階段 `global_meshing` |
| `A2` | 3.4 / 1.9995 | 同上 |
| `A-gap` | 0 / 1.995 | 成功填網，保留 `0.005` 間隙，無接觸事件 |
| `A-touch` | 0 / 2 | 前緣恰好相遇，得到 `region_merge / rectangle` |

兩個失敗案例的訊息都是 `boundaries 1 and 2 intersect, touch, or lie within tolerance`。接手時先在 `ContactSearch._find_witnesses` 及 `reachable` 記錄實際掃掠端點與餘隙，再對照全域填網採用的容差。待定的是幾何規則：若要保留正間隙，可評估局部縮短這一層，留下能填網的距離。若允許吸收容差內的正間隙，需明定適用條件，並驗證牆體遮蔽、遠端導引線和可解析的間隙仍會保留。[接觸搜尋](../../src/mesher/mesh2d/adapter/_join_search.py) · [掃掠計算](../../src/mesher/mesh2d/adapter/_contact.py)

## B．遠端座標靠近真正的角點接觸

第二塊改為平移 `(4, 4)`，`layer_size=2` 時兩個外擴角恰好在 `(3, 3)` 相遇。加入遠端水平線（`x=9…12`），或加入左下角在 `(10, 2.9993)` 的第三個 seed，都在該接點之外。只要遠端幾何的 y 座標靠近 3，下列案例便會在 `local_layers` 報錯。

| 腳本標籤 | 條件 | 工作樹結果 |
| --- | --- | --- |
| `B-line-low` | 導引線 y=2.9993 | `unmeshable_contact`，`a target front omitted the point contact` |
| `B-line-high` | 導引線 y=3.0007 | `topology_change`，`free fronts meet at a nonmanifold point` |
| `B-seed`、`B-seed-next` | 遠端 seed，分別要求一層、兩層 | 同 `B-line-low` |
| `B-point` | 無遠端幾何，兩層 | 成功，只有一個 `point_contact` |
| `B-overlap` | 保留遠端 seed，第一層改為 2.0004 | 出現實際重疊，成功產生 `region_merge / corner_extension` |

在基準 `35b7e0c`，兩個 `B-seed` 案例能回傳網格，但都把單點相遇判成了 `corner_extension`。驗收時要查事件種類與共用節點，僅確認 API 成功會漏掉這個拓撲差異。

可從 `build_point_targets` 開始追。它用預測接點 `p` 查 `interfaces.node_ids`，再檢查兩側新生元素是否都用到該節點。`faces_from_outlines` 重建未填區時，則以輪廓座標找出已登記的接點，供 `cycles` 區分相鄰扇區。對 `B-line-low` 和 `B-line-high` 分別印出預測接點、兩側實際產生的角點座標與 node ID、重建後的輪廓座標，即可檢查是哪一步先失去對應。先前只更換接點查表座標的試驗，仍在後段遇到過短邊或重複外露節點；應追到下一層及最終填網。[接點建層](../../src/mesher/mesh2d/adapter/_local_layers.py) · [輪廓與扇區重建](../../src/mesher/mesh2d/adapter/_free_faces.py)

## 重現方式

在 repo 根目錄執行下段。失敗時會印出錯誤碼、階段和訊息，同時斷言輸入的節點及元素陣列內容仍與呼叫前一致。成功時只列出 `point_contact` 和 `region_merge` 事件，`node_id` 的數值可隨實作改變。

```sh
PYTHONPATH=src venv/bin/python - <<'PY'
import numpy as np
from mesher.mesh2d.adapter import QuadLayerError, generate_full_adaptive_mesh
from mesher.mesh2d.editor import EditorMesh2D
from tests.unit.mesh2d.test_full_adaptive_mesh import _block, _cell_mesh, _rectangle

def run(label, x, sizes, guide_y=None, third=False):
    a, b = _cell_mesh(_block()), _cell_mesh(_block())
    b.nodes[:, :2] += [x, 4.]
    mesh = EditorMesh2D.merge(a, b)
    if third:
        c = _cell_mesh(_block())
        c.nodes[:, :2] += [10., 2.9993]
        mesh = EditorMesh2D.merge(mesh, c)
    initial = mesh.nodes.copy(), mesh.elements.copy()
    guides = [] if guide_y is None else [[(9., guide_y), (12., guide_y)]]
    try:
        result = generate_full_adaptive_mesh(
            mesh, sizes, outer_outline=_rectangle(-6, -6, 16 if third else 13, 14),
            pattern_lines=guides, tolerance=.001)
    except QuadLayerError as err:
        print(label, err.code, err.context.get('stage'), str(err))
        np.testing.assert_array_equal(mesh.nodes, initial[0])
        np.testing.assert_array_equal(mesh.elements, initial[1])
    else:
        print(label, [(e['kind'], e.get('shape'), e.get('node_id'))
                      for e in result.diagnostics['contact_events']
                      if e['kind'] in ('point_contact', 'region_merge')])

run('A1', 0., [1.9995])
run('A2', 3.4, [1.9995])
run('A-gap', 0., [1.995])
run('A-touch', 0., [2.])
run('B-line-low', 4., [2.], guide_y=2.9993)
run('B-line-high', 4., [2.], guide_y=3.0007)
run('B-seed', 4., [2.], third=True)
run('B-seed-next', 4., [2., 1.], third=True)
run('B-point', 4., [2., 1.])
run('B-overlap', 4., [2.0004], third=True)
PY
```

## 修正驗收

- **A**：依選定的餘隙規則替 `A1`、`A2` 加入回歸測試，檢查實際間隙或補區及最終網格。保留 `A-gap`、`A-touch` 與既有牆體遮蔽測試作為邊界對照。
- **B**：兩個方向的遠端導引線與第三個 seed 都應允許第一層只有一個 `point_contact`，且 `added_elements == 0`。兩個第一層 front 的節點 ID 交集須恰為 `{event['node_id']}`。兩層案例須能完成下一層及最終填網，`B-overlap` 則應保留正面積補區。
- **網格**：沿用 `assert_complete` 檢查 seed 節點與既有元素、全域覆蓋及嚴格凸的逆時針 Quad4，並驗證導引線由網格邊覆蓋。可先執行 `PYTHONPATH=src venv/bin/python -m unittest tests.unit.mesh2d.test_join_integration tests.unit.mesh2d.test_full_point_contact -q`。[完整網格斷言](../../tests/unit/mesh2d/test_full_adaptive_mesh.py) · [點接觸測試](../../tests/unit/mesh2d/test_full_point_contact.py)
