P=".venv/bin/python -m training.train_temporal --seq ../cache/seq_w16n --out ../cache/texp --epochs 60 --patience 12 --emb-drop 0.5 --wd 0.05 --still-light-ignore"
$P --tag _w16_E1
$P --tag _w16_E2 --freeze-neg 0.3
$P --tag _w16_E3 --freeze-neg 0.15
$P --tag _w16_E4 --freeze-neg 0.3 --hard-neg-model models/temporal_tcn.pt
$P --tag _w16_E5 --freeze-neg 0.3 --emb-drop 0.7
