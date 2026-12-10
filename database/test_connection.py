import mysql.connector


connection = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="12345678",
    database="fingerprint_db"
)


if connection.is_connected():
    print("Kết nối MySQL thành công!")

    cursor = connection.cursor()

    cursor.execute("SELECT DATABASE();")

    result = cursor.fetchone()

    print("Database hiện tại:", result[0])

    cursor.close()
    connection.close()