# Wikipedia Corpus
echo "Processing Wikipedia corpus."
bash vault/extract_wikipedia.sh

echo "Processing HotPotQA."
python vault/hotpotqa.py

echo "Processing NQ."
python vault/nq.py

echo "Processing MS MARCO."
python vault/msmarco.py

echo "Processing GovReport."
python vault/govreport.py

echo "Processing SummScreen."
python vault/summscreen.py

echo "Processing QMSum."
python vault/qmsum.py
