const output = document.getElementById('output');
const readSmiles = () => document.getElementById('smiles').value.split('\n').map(x => x.trim()).filter(Boolean);

document.getElementById('predictBtn').onclick = async () => {
  const res = await fetch('/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ smiles: readSmiles() })
  });
  output.textContent = JSON.stringify(await res.json(), null, 2);
};

document.getElementById('drawBtn').onclick = async () => {
  const smiles = readSmiles()[0];
  const res = await fetch('/draw', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ smiles })
  });
  const data = await res.json();
  document.getElementById('mol').src = `data:image/png;base64,${data.image_base64}`;
};

document.getElementById('batchBtn').onclick = async () => {
  const file = document.getElementById('csvFile').files[0];
  const form = new FormData();
  form.append('file', file);
  const res = await fetch('/batch_predict', { method: 'POST', body: form });
  const blob = await res.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'batch_predictions.csv';
  a.click();
};
