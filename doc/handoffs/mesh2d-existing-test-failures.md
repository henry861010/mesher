# Mesh2D 交接：8 個斷言失敗與 4 個錯誤

2026-12-02，分支 `feature/adapter`，HEAD 為 `35b7e0c`。接手時請先看 `git status --short --branch`，接觸容差修正仍在工作樹。修正後的完整 Mesh2D 單元測試跑了 1,312 項，得到 `FAILED (failures=8, errors=4)`。以修正前保存的 `src` 工作樹快照重跑下方聚焦指令，再用目前工作樹重跑，兩次都得到同樣的 12 筆。快照已含當時未提交的 sweep 修改；這份比對能確認問題在本輪修正前已存在，首次引入的 commit 尚未定位。[接觸容差案例與幾何說明](full-adapter-contact-tolerance.md)

## 快速重現

從 repo 根目錄執行。這組指令約 1–2 秒，跑 11 個測試方法。`unittest` 會將 `clipped=False` 和 `clipped=True` 分別計為失敗或錯誤，因此會印出 12 筆。Fillet 案例需要 `process_flow_kernel` 和 `shapely`；若看到 `skipped`，請先確認使用 repo 的 `venv`。

```sh
PYTHONPATH=src:. venv/bin/python -m unittest -v \
  tests.unit.mesh2d.test_outer_corner_spacing \
  tests.unit.mesh2d.test_full_corner_spacing \
  tests.unit.mesh2d.imprint_line.test_debug_fillet.DebugFilletTests.test_package_corner_uses_one_outward_layer
```

## 8 個斷言失敗

下表按排查順序排列。位置是測試中**第一個失敗的斷言**，行號對應交接時的工作樹。

| 編號 | 測試方法與條件 | 預期 | 實際 |
|---|---|---|---|
| F1 | `test_contacts_slide_on_both_supports_and_improve_the_following_layer`，[單層外角，第 54 行](../../tests/unit/mesh2d/test_outer_corner_spacing.py#L54) | 底側接點、角點、左側接點依序為 `(0.2,-1)、(-0.5,-1)、(-0.5,-0.2)` | 依序為 `(0,-1)、(-0.5,-1)、(-0.5,0)`。兩個接點都停在原投影位置。 |
| F2 | `test_transverse_pattern_pins_just_one_arm`，[單層外角，第 87 行](../../tests/unit/mesh2d/test_outer_corner_spacing.py#L87) | 橫跨接縫的 pattern 固定底側；左側接點仍可沿 `x=-0.5` 滑動，應有 `y < -1e-8` | 底側固定的檢查通過，左側接點的 `y=0.0`。 |
| F3 | `test_balancing_backtracks_and_moves_seam_midpoint_with_the_endpoint`，[單層外角，第 100 行](../../tests/unit/mesh2d/test_outer_corner_spacing.py#L100) | 回退後採用較小位移，端點滿足 `-0.175 + 1e-8 < y < -1e-8` | 端點 `y=0.0`，上界斷言失敗。後續的接縫中點與元素長寬比斷言尚未執行。 |
| F4 | `test_certification_failure_restores_original_contacts_and_diagnostics`，[單層外角，第 131 行](../../tests/unit/mesh2d/test_outer_corner_spacing.py#L131) | 測試攔截已移動的底側接點，拒絕該候選，`rejected` 至少有一筆，之後才檢查回退結果 | `rejected == []`。攔截條件沒有命中，後續回退行為尚未驗證。 |
| F5 | `test_infeasible_preferred_fixed_layout_retries_with_same_global_interface`，[完整建網，第 65 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L65) | 固定介面先嘗試偏好的平衡配置，遭測試拒絕後重試，順序為 `[True, False]` | 只記錄到 `[False]`。兩次嘗試是否共用同一介面的斷言尚未執行。 |
| F6 | `test_replanning_after_global_validation_discards_staged_layers_and_node_ids`，`clipped=False`，[完整建網，第 111 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L111) | 第一次送交全域驗證的候選含節點 `(-0.25,-0.125)`，測試據此注入失敗以觸發重規劃 | `attempts[0] == False`，第一次候選就缺少該座標。 |
| F7 | `test_replanning_after_global_validation_discards_staged_layers_and_node_ids`，`clipped=True`，[完整建網，第 111 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L111) | 加入會碰牆的第二塊 seed 後，第一次候選同樣應含 `(-0.25,-0.125)` | `attempts[0] == False`，同樣未觸發預定的注入失敗。 |
| F8 | `test_package_corner_uses_one_outward_layer`，[Fillet 範例，第 111 行](../../tests/unit/mesh2d/imprint_line/test_debug_fillet.py#L111) | 指定 package corner 的 `corner.inner` 為 `11623.846153846154` | `11492.5`，少了約 `131.346154`。前一個斷言已確認共有 90 個 transition。 |

## 4 個執行錯誤

四筆都是 `KeyError: 'balanced_outer_contacts'`。`plan_quad_sections(...)` 已回傳，但測試讀取 `plan.diagnostics["balanced_outer_contacts"]` 時缺少這個鍵。四筆都停在呼叫 `generate_full_adaptive_mesh(...)` **之前**。這裡的 `clipped` 指是否加入會碰右牆的第二塊 seed。

| 編號 | 測試方法 | 條件 | 發生位置與原本要驗證的行為 |
|---|---|---|---|
| E1 | `test_closer_global_node_preserves_previewed_contact_in_both_schedulers` | `clipped=False` | [第 33 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L33)。預覽應列出角 0 的 outgoing 接點，供普通排程核對最終節點。 |
| E2 | `test_closer_global_node_preserves_previewed_contact_in_both_schedulers` | `clipped=True` | [第 33 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L33)。碰牆版本在同一個預覽查表處中斷。 |
| E3 | `test_remote_guides_remain_distinct_when_balanced_front_bridges_their_tolerance` | `clipped=False` | [第 80 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L80)。預覽應給出接點 `(-0.25,-0.125)`，後續才會檢查最終接點與兩條遠端導引線。 |
| E4 | `test_remote_guides_remain_distinct_when_balanced_front_bridges_their_tolerance` | `clipped=True` | [第 80 行](../../tests/unit/mesh2d/test_full_corner_spacing.py#L80)。碰牆版本也停在預覽查表，尚未檢查導引線。 |

## 建議接手順序

1. **先查單層為何沒有產生平衡接點（F1–F4）。** 在目前的 `src` 搜尋 `balance_outer_contacts`，只找到函式定義；該函式的成功分支會寫入 `balanced_outer_contacts`。先以 F1 追蹤預覽與實際建層是否呼叫它，再確認當前設計是否仍要求啟用平衡。這是排查線索，尚未證實為全部案例的根因。[平衡函式](../../src/mesher/mesh2d/adapter/layer/_construction/corner_spacing.py#L162)
2. **接著驗證完整建網的兩種排程（E1–E4、F5–F7）。** E1–E4 需要角 0、`side="outgoing"` 的有效紀錄及可用的 `seam_id`；只補空清單，下一個 `next(...)` 仍會失敗。預覽恢復後再確認 F5 的兩次嘗試共用同一個 `outline_o`，以及 F6、F7 的驗證失敗會丟棄舊 layer 與 node ID。E3、E4 還要確認 `y=-0.12575` 和 `y=-0.12425` 兩條有限導引線的端點都保留。[完整排程測試](../../tests/unit/mesh2d/test_full_corner_spacing.py)
3. **獨立追查 Fillet 的座標來源（F8）。** 測試載入 `mm2_optimize_v1.py`，指定 `mesh_snap`，並以 `_prepare_plan` 取得規劃結果。可用 `axis=0`、`side=0`、`band.start=12867.5`、`bounds[1]=10935` 選出同一個 transition，核對 `inner` 的計算依據。後續斷言還要求 `bounds[0] ≈ 10655.192307692309` 及 3 個 cells。[範例入口](../../examples/mm2_optimize_v1.py#L131) · [測試條件](../../tests/unit/mesh2d/imprint_line/test_debug_fillet.py#L105)

完成後先重跑聚焦指令，確認 12 筆都消失，再從 repo 根目錄執行完整 Mesh2D 測試，連同本輪新增的接觸容差與 pattern 覆蓋案例一起驗證。

```sh
PYTHONPATH=src:. venv/bin/python -m unittest discover -s tests/unit/mesh2d -t . -q
```
