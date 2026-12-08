#!/bin/bash
# Подвійний клік у Finder — запускає сайт «Прогноз відтоку клієнтів» на цьому комп'ютері.
cd "$(dirname "$0")" || exit 1
LOG="$(pwd)/launch_log.txt"
exec > >(tee "$LOG") 2>&1
echo "=== Прогноз відтоку клієнтів: запуск сайту ($(date)) ==="
echo "Python: $(command -v python3) — $(python3 --version 2>&1)"
echo "Вільно на диску: $(df -h . | tail -1 | awk '{print $4}')"

if ! python3 -c "import streamlit, tensorflow, sklearn, imblearn, pandas, certifi" 2>/dev/null; then
  echo "Перший запуск: встановлюю бібліотеки (кілька хвилин, ≈1 ГБ)…"
  python3 -m pip install --user --no-cache-dir --no-warn-script-location \
      streamlit tensorflow scikit-learn imbalanced-learn pandas certifi || {
    echo; echo "ПОМИЛКА: не вдалося встановити бібліотеки."; read -p "Enter — закрити"; exit 1; }
fi
python3 -c "import streamlit, tensorflow, sklearn, imblearn, pandas; print('Бібліотеки OK: streamlit', streamlit.__version__, '· tensorflow', tensorflow.__version__)" || {
  echo "ПОМИЛКА: бібліотеки не імпортуються."; read -p "Enter — закрити"; exit 1; }

echo; echo "Запускаю сайт… (щоб зупинити — закрий це вікно)"
python3 -m streamlit run app.py --server.port 8501 &
SERVER=$!
for i in $(seq 1 90); do
  if curl -s -o /dev/null http://localhost:8501; then
    echo "Сайт працює: http://localhost:8501"; open "http://localhost:8501"; break
  fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "ПОМИЛКА: сайт зупинився під час запуску (див. текст вище)"; break; fi
  sleep 1
done
wait $SERVER
echo "Сайт зупинено."; read -p "Enter — закрити"
