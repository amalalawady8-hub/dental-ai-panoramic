import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import streamlit as st
from predict import MODALITIES, predict_all

st.title("Dental Radiograph Research Demo")
st.caption("Select the known radiograph type. Predictions are research outputs.")
modality = st.selectbox("Radiograph type",MODALITIES)
upload = st.file_uploader("Upload image",type=["png","jpg","jpeg","tif","dcm"])
if upload and st.button("Run selected models"):
    with TemporaryDirectory() as temporary:
        root=Path(temporary)
        source=root/("image"+Path(upload.name).suffix.lower())
        source.write_bytes(upload.getvalue())
        try:
            report=predict_all(source,modality,root)
            st.json(report)
            for cohort,result in report["results"].items():
                if result.get("overlay"):
                    st.image(str(root/result["overlay"]),caption=cohort)
            target=root/"results.zip"
            with ZipFile(target,"w") as archive:
                for path in root.iterdir():
                    if path not in (source,target): archive.write(path,path.name)
            st.download_button("Download results",target.read_bytes(),"dental_predictions.zip","application/zip")
        except Exception as error:
            st.error(str(error))
