#include <iostream>     // Подключаю библиотеку для ввода и вывода
#include <vector>       // Использую vector, чтобы удобно работать с массивом
#include <cstdlib>      // Нужна для функции rand()
#include <ctime>        // Использую для инициализации генератора случайных чисел
#include <climits>      // Здесь есть INT_MIN и INT_MAX
#include <omp.h>        // Подключаю OpenMP для параллельных вычислений

using namespace std;

int main() {
    // Задаю размер массива
    const int SIZE = 10000;

    // Создаю массив (vector) из 10 000 элементов
    vector<int> arr(SIZE);

    // Инициализирую генератор случайных чисел текущим временем
    srand(time(nullptr));

    // Заполняю массив случайными числами от 0 до 9999
    for (int i = 0; i < SIZE; i++) {
        arr[i] = rand() % 10000;
    }

    /* =========================
       ПОСЛЕДОВАТЕЛЬНАЯ ВЕРСИЯ
       ========================= */

    // Инициализирую минимальное и максимальное значения
    int min_seq = INT_MAX;
    int max_seq = INT_MIN;

    // Засекаю время начала последовательного выполнения
    double start_seq = omp_get_wtime();

    // Последовательно прохожусь по массиву
    for (int i = 0; i < SIZE; i++) {
        if (arr[i] < min_seq)
            min_seq = arr[i];
        if (arr[i] > max_seq)
            max_seq = arr[i];
    }

    // Засекаю время окончания
    double end_seq = omp_get_wtime();

    /* =========================
       ПАРАЛЛЕЛЬНАЯ ВЕРСИЯ (OpenMP)
       ========================= */

    // Инициализирую переменные для параллельного поиска
    int min_par = INT_MAX;
    int max_par = INT_MIN;

    // Засекаю время начала параллельного выполнения
    double start_par = omp_get_wtime();

    // Использую директиву OpenMP для параллельного цикла
    // reduction нужен, чтобы корректно найти общий минимум и максимум
    #pragma omp parallel for reduction(min:min_par) reduction(max:max_par)
    for (int i = 0; i < SIZE; i++) {
        if (arr[i] < min_par)
            min_par = arr[i];
        if (arr[i] > max_par)
            max_par = arr[i];
    }

    // Засекаю время окончания параллельной версии
    double end_par = omp_get_wtime();

    /* =========================
       ВЫВОД РЕЗУЛЬТАТОВ
       ========================= */

    cout << "Последовательная версия:" << endl;
    cout << "Минимум = " << min_seq << ", Максимум = " << max_seq << endl;
    cout << "Время выполнения: " << end_seq - start_seq << " секунд" << endl << endl;

    cout << "Параллельная версия (OpenMP):" << endl;
    cout << "Минимум = " << min_par << ", Максимум = " << max_par << endl;
    cout << "Время выполнения: " << end_par - start_par << " секунд" << endl;

    return 0;
}