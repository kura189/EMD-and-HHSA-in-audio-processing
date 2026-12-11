# Uruchamianie skryptów w Windows

Skrypty działają na **Pythonie 3.12**.

1. Zainstaluj Python 3.12. Rozpakuj archiwum projektu i otwórz PowerShell w katalogu zawierającym pliki `requirements.txt` i `uruchom_wszystko.py`.

2. Utwórz środowisko wirtualne i zainstaluj zależności.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Uruchom wszystkie eksperymenty.

   ```powershell
   .\.venv\Scripts\python.exe .\uruchom_wszystko.py
   ```

   Aby wykonać krótszy przebieg testowy z jednym procesem roboczym, użyj poniższego polecenia.

   ```powershell
   .\.venv\Scripts\python.exe .\uruchom_wszystko.py --quick --njobs 1
   ```

Po zakończeniu skrypt wyświetli ścieżkę do katalogu z wynikami i wykresami. Domyślnie każde wykonanie tworzy osobny podkatalog w `uruchomienia/`.

Uwaga: nie posiadam praw autorskich do upubliczniania plików audio. Pliki .wav użyte do analizy mogą być dostarczone na żądanie.
