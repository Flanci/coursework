Для запуска:
1. Создайте окружение(можно без него):
python -m venv venv
1.2. Активируйте окружение:
Windows: 
venv\Scripts\activate
Mac / Linux:
source venv/bin/activate
2. Установите нужные библиотеки:
pip install fastapi uvicorn pandas numpy pymorphy3 python-multipart
3. Запустите сервер:
python server.py
4. В браузере вставьте http://localhost:8000
