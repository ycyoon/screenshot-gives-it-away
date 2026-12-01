"""Post-review additional analyses (exploratory): (2) control-screen quality flag, (3) what was logged between the control screen and the click.

(2) The dataset flags each browser turn's screenshot as good / broken / missing (state.screenshot_status). Inflation is recomputed on
    pairs whose control screen C1 (and the placebo screen C2) also carry "good". Note: scripts/41 (weblinx.turns) only adds turns with a
    good screenshot to the history from which controls are drawn, so this restriction is expected to keep every pair.
(3) Replay entries strictly between the C1 turn and the clicked turn A are classified hierarchically:
      none          nothing logged
      chat_only     only chat utterances
      other_click   at least one navigator click
      text_input    textInput / paste / change / submit (no click)
      tab_or_load   tab switch / create / remove or page load (no click or text input)
      scroll        scroll only (plus chat)
      other(...)    copy / hover only
    The C1 turn's own browser event (the action logged with the control screenshot) is reported separately as intent_C1, because
    it necessarily happens after (or with) the control capture. "No navigator action in between" is reported at three strictness levels:
      L1 no browser event strictly between (chat allowed); L2 nothing logged strictly between;
      L3 = L2 and the control turn's own event is a scroll / copy / hover (no click or text entry on the control turn itself).
Both models (Qwen3-VL-8B, Qwen2.5-VL-7B), 2,628 pairs, 500 demonstrations; cluster bootstrap and sign-flip by demonstration.
"""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("70_review_common.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

m = rc.pair_meta()
m["cat"] = m.between_C1_A.map(rc.category)
m["n_between_browser"] = m.between_C1_A.map(lambda ev: sum(not e.startswith("chat_") for e in ev))
res = {"label": rc.LABEL, "item2_control_quality": {}, "item3_intervening": {}}
res["item2_control_quality"]["status_counts"] = {"A": m.status_A.value_counts(dropna=False).to_dict(),
                                                 "C1": m.status_C1.value_counts(dropna=False).to_dict(),
                                                 "C2_among_placebo_pairs": m.status_C2.dropna().value_counts().to_dict()}
for model in ["qwen3vl8b", "qwen25vl7b"]:
    e = rc.load_e2(model).join(m, how="inner", rsuffix="_m")
    good = e[(e.status_C1 == "good") & (e.status_A == "good")]
    res["item2_control_quality"][model] = {"all_pairs": rc.S(e.A - e.C1, e.group), "control_good": rc.S(good.A - good.C1, good.group),
                                           "hit_A": float(good.A.mean()), "hit_C1": float(good.C1.mean())}
    r3 = {"by_category": {}, "by_intent_C1": {}, "no_navigator_action": {}}
    for k, g in e.groupby("cat"):
        r3["by_category"][k] = {"n": int(len(g)), "hit_A": float(g.A.mean()), "hit_C1": float(g.C1.mean()), "diff": rc.S(g.A - g.C1, g.group)}
    for k, g in e.groupby("intent_C1"):
        r3["by_intent_C1"][k] = {"n": int(len(g)), "diff": rc.S(g.A - g.C1, g.group)}
    L1 = e.n_between_browser == 0
    L2 = e.cat == "none"
    L3 = L2 & e.intent_C1.isin(["scroll", "copy", "hover"])
    for name, mask in [("L1_no_browser_event_between", L1), ("L2_nothing_logged_between", L2), ("L3_L2_and_control_event_scroll_copy_hover", L3),
                       ("complement_of_L1", ~L1)]:
        g = e[mask]
        r3["no_navigator_action"][name] = {"n": int(len(g)), "hit_A": float(g.A.mean()), "hit_C1": float(g.C1.mean()), "diff": rc.S(g.A - g.C1, g.group)}
    res["item3_intervening"][model] = r3
res["item3_intervening"]["category_counts"] = m.cat.value_counts().to_dict()
res["item3_intervening"]["intent_C1_counts"] = m.intent_C1.value_counts().to_dict()
json.dump(res, open(rc.RESULTS / "72_control_quality_intervening.json", "w"), indent=1)
print(json.dumps(res["item2_control_quality"]["status_counts"]))
for model in ["qwen3vl8b", "qwen25vl7b"]:
    print("==", model, "all", rc.fmt(res["item2_control_quality"][model]["all_pairs"]), "| control good", rc.fmt(res["item2_control_quality"][model]["control_good"]))
    r3 = res["item3_intervening"][model]
    for sec in ["by_category", "no_navigator_action", "by_intent_C1"]:
        for k, v in r3[sec].items():
            print(f"  {sec:20s} {k:45s} {rc.fmt(v['diff'])}")
