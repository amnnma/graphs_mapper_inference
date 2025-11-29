# Inference App (Streamlit)

Minimal UI สำหรับทดสอบโมเดลบนเครื่องอื่นโดยไม่ต้องพึ่งโค้ดฝึก

## Structure

```
inference_app/
  app.py          # Streamlit UI
  config.yaml     # พาธไปยัง graph/metadata/checkpoint
  requirements.txt
  README.md
  .gitignore      # กันไฟล์ใหญ่/pt
```

## requirements

- Python 3.9+ พร้อมอินเทอร์เน็ตติดตั้งแพ็กเกจ
- Artefact ตาม `config.yaml` (ไม่รวมใน zip):
  - `data/derived/tmt_rxnorm_merged_graph.pt`
  - `data/derived/tmt_rxnorm_merged_nodes.json`
  - `checkpoints/best.pt`
  - ปรับพาธใน `config.yaml` ให้ตรงกับตำแหน่งไฟล์จริง

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r inference_app/requirements.txt
# หรือถ้าอยู่คนละ repo ให้ pip install -e . เพื่อนำเข้า graph_mapper

cd inference_app
streamlit run app.py
```

## Create zip for distribution

```bash
chmod +x pack_inference.sh
./pack_inference.sh
```

จะได้ไฟล์ `inference_app_bundle.zip` (ไม่รวม artefact ขนาดใหญ่)

#
