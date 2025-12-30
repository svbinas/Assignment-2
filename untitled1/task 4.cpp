// Я подключаю iostream, чтобы печатать результаты в консоль
#include <iostream>
// Я подключаю vector, чтобы удобно хранить массив на CPU
#include <vector>
// Я подключаю algorithm, чтобы проверять правильность через std::is_sorted
#include <algorithm>
// Я подключаю random, чтобы нормально генерировать случайные числа
#include <random>
// Я подключаю chrono, чтобы мерить время на CPU (для сравнения, если нужно)
#include <chrono>

// Я подключаю CUDA runtime, чтобы работать с cudaMalloc/cudaMemcpy и т.д.
#include <cuda_runtime.h>

using namespace std;

// -------------------------------
// Я делаю макрос проверки CUDA-ошибок,
// чтобы сразу видеть, если что-то пошло не так
// -------------------------------
#define CUDA_CHECK(call) do {                                           \
    cudaError_t err = (call);                                           \
    if (err != cudaSuccess) {                                           \
        cerr << "CUDA error: " << cudaGetErrorString(err)               \
             << " at " << __FILE__ << ":" << __LINE__ << endl;          \
        exit(1);                                                        \
    }                                                                   \
} while(0)

// -------------------------------
// Я выбираю размер чанка (подмассива) на один CUDA-блок.
// Важно: CHUNK должен быть степенью двойки для битоник-сортировки.
// 1024 — нормальный компромисс для учебного задания.
// -------------------------------
constexpr int CHUNK = 1024;

// -------------------------------
// Kernel 1: Я сортирую каждый подмассив (чанк) внутри отдельного блока.
// Я делаю это битоник-сортировкой в shared memory.
// -------------------------------
__global__ void sort_chunks_bitonic(int* d, int n) {
    // Я создаю shared memory для хранения чанка внутри блока
    __shared__ int s[CHUNK];

    // Я беру индекс потока внутри блока
    int tid = threadIdx.x;

    // Я вычисляю начало чанка для текущего блока
    int base = blockIdx.x * CHUNK;

    // Я беру глобальный индекс элемента, который этот поток загрузит
    int idx = base + tid;

    // Если индекс в пределах массива, я загружаю реальное значение
    if (idx < n) s[tid] = d[idx];
    // Иначе я кладу "очень большое" число, чтобы оно ушло в конец при сортировке
    else s[tid] = INT_MAX;

    // Я синхронизирую потоки, чтобы весь shared memory был заполнен
    __syncthreads();

    // Я делаю битоник-сортировку внутри чанка
    // k — размер “собираемого” битоник-блока
    for (int k = 2; k <= CHUNK; k <<= 1) {
        // j — шаг сравнения внутри блока k
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Я вычисляю индекс партнёра для сравнения через XOR
            int ixj = tid ^ j;

            // Я сравниваю только если партнёр "справа", чтобы не делать двойную работу
            if (ixj > tid) {
                // Я определяю направление сортировки (вверх/вниз) для текущего k
                bool ascending = ((tid & k) == 0);

                // Я беру значения для сравнения
                int a = s[tid];
                int b = s[ixj];

                // Если мне нужно сортировать по возрастанию
                if (ascending) {
                    // Я меняю местами, если порядок неправильный
                    if (a > b) { s[tid] = b; s[ixj] = a; }
                } else {
                    // Если сортирую по убыванию
                    if (a < b) { s[tid] = b; s[ixj] = a; }
                }
            }

            // Я синхронизирую потоки после каждого шага
            __syncthreads();
        }
    }

    // После сортировки я записываю отсортированный чанк обратно в глобальную память
    if (idx < n) d[idx] = s[tid];
}

// -------------------------------
// Kernel 2: Я делаю параллельное слияние двух соседних отсортированных подмассивов.
// Каждый блок сливает одну пару ран (left..mid) и (mid..right).
// Каждый поток пишет несколько элементов результата подряд.
// -------------------------------
__global__ void merge_pass(const int* in, int* out, int n, int run) {
    // Я определяю номер "пары ран", которую будет сливать этот блок
    int pairId = blockIdx.x;

    // Я вычисляю границы двух ран: [L, M) и [M, R)
    int L = pairId * (2 * run);
    int M = min(L + run, n);
    int R = min(L + 2 * run, n);

    // Если левый индекс уже за пределами массива — я ничего не делаю
    if (L >= n) return;

    // Я беру индекс потока
    int tid = threadIdx.x;

    // Я задаю сколько элементов всего надо вывести в этом сливании
    int total = R - L;

    // Я распределяю выходной диапазон между потоками (каждый поток получает кусок)
    int chunkPerThread = (total + blockDim.x - 1) / blockDim.x;

    // Я считаю начало и конец куска для текущего потока
    int outBegin = tid * chunkPerThread;
    int outEnd   = min(outBegin + chunkPerThread, total);

    // Если моему потоку нечего писать — выхожу
    if (outBegin >= outEnd) return;

    // Я буду писать в out начиная с позиции L + outBegin
    int outPos = L + outBegin;

    // Я делаю "поисковую" инициализацию:
    // Я нахожу примерные позиции i и j в двух ран, чтобы начать слияние ближе к нужной диагонали.
    // Это упрощённый вариант, не самый оптимальный, но рабочий и понятный.
    int i = 0;
    int j = 0;

    // Я хочу пропустить outBegin элементов в объединённом массиве.
    // Для этого я двигаюсь по диагонали и корректирую через бинарный поиск.
    int k = outBegin;

    // Я ограничиваю i в пределах [max(0, k - (lenB)), min(k, lenA)]
    int lenA = M - L;
    int lenB = R - M;
    int iMin = max(0, k - lenB);
    int iMax = min(k, lenA);

    // Я делаю бинарный поиск по i, чтобы найти split (merge-path идея)
    while (iMin < iMax) {
        int iMid = (iMin + iMax) / 2;
        int jMid = k - iMid;

        int aLeft  = (iMid > 0) ? in[L + iMid - 1] : INT_MIN;
        int aRight = (iMid < lenA) ? in[L + iMid] : INT_MAX;

        int bLeft  = (jMid > 0) ? in[M + jMid - 1] : INT_MIN;
        int bRight = (jMid < lenB) ? in[M + jMid] : INT_MAX;

        if (aLeft > bRight) {
            iMax = iMid;
        } else if (bLeft > aRight) {
            iMin = iMid + 1;
        } else {
            iMin = iMid;
            break;
        }
    }

    // Я фиксирую стартовые i и j для моего потока
    i = iMin;
    j = k - i;

    // Теперь я реально выполняю слияние, но только для диапазона [outBegin, outEnd)
    for (int t = outBegin; t < outEnd; t++) {
        // Если элементы во второй ране закончились — беру из первой
        if (j >= lenB) {
            out[outPos++] = in[L + i++];
        }
        // Если элементы в первой ране закончились — беру из второй
        else if (i >= lenA) {
            out[outPos++] = in[M + j++];
        }
        // Иначе беру меньший элемент из двух ран
        else {
            int aVal = in[L + i];
            int bVal = in[M + j];
            if (aVal <= bVal) out[outPos++] = in[L + i++];
            else              out[outPos++] = in[M + j++];
        }
    }
}

// -------------------------------
// Я делаю функцию на CPU, которая запускает GPU merge sort,
// меряет время на GPU и возвращает отсортированный массив назад.
// -------------------------------
double gpu_merge_sort(vector<int>& data) {
    // Я беру размер массива
    int n = (int)data.size();

    // Я выделяю память на GPU для входного массива
    int* d_a = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_a, n * sizeof(int)));

    // Я выделяю второй буфер на GPU для "перекладывания" во время merge pass
    int* d_b = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_b, n * sizeof(int)));

    // Я копирую данные с CPU на GPU
    CUDA_CHECK(cudaMemcpy(d_a, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    // Я создаю CUDA-события для замера времени на GPU
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Я ставлю старт таймера
    CUDA_CHECK(cudaEventRecord(start));

    // -------- Шаг 1: Я делю массив на чанки и сортирую каждый чанк отдельным блоком --------
    // Я считаю количество блоков: по одному блоку на каждый чанк
    int numBlocksChunks = (n + CHUNK - 1) / CHUNK;

    // Я запускаю kernel сортировки чанков:
    // blockDim.x = CHUNK, чтобы каждый поток отвечал за 1 элемент чанка
    sort_chunks_bitonic<<<numBlocksChunks, CHUNK>>>(d_a, n);

    // Я проверяю, что kernel запустился без ошибок
    CUDA_CHECK(cudaGetLastError());

    // -------- Шаг 2: Я делаю итеративные проходы слияния (bottom-up merge sort) --------
    // run — текущий размер отсортированного блока (сначала CHUNK)
    int run = CHUNK;

    // Я буду чередовать вход/выход между d_a и d_b
    const int* in = d_a;
    int* out = d_b;

    // Пока размер ран меньше размера массива — продолжаю слияния
    while (run < n) {
        // Я считаю, сколько пар ран нужно слить: одна пара = 2*run элементов
        int numPairs = (n + (2 * run) - 1) / (2 * run);

        // Я выбираю количество потоков в блоке для merge kernel
        // 256 — стандартно нормальный вариант
        int threads = 256;

        // Я запускаю merge_pass: каждый блок сливает одну пару ран
        merge_pass<<<numPairs, threads>>>(in, out, n, run);

        // Я проверяю ошибки запуска kernel
        CUDA_CHECK(cudaGetLastError());

        // Я увеличиваю размер ран в 2 раза (как в обычном merge sort)
        run *= 2;

        // Я меняю местами буферы: теперь результат становится входом
        const int* tmpIn = in;
        in = out;
        out = (tmpIn == d_a) ? d_a : d_b;
    }

    // Я ставлю конец таймера
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    // Я получаю время в миллисекундах
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Я выясняю, в каком буфере лежит финальный результат
    // Если после цикла in указывает не на d_a, значит результат в d_b
    const int* d_result = in;

    // Я копирую результат обратно на CPU
    CUDA_CHECK(cudaMemcpy(data.data(), d_result, n * sizeof(int), cudaMemcpyDeviceToHost));

    // Я освобождаю CUDA-события
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Я освобождаю память на GPU
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));

    // Я возвращаю время в секундах (чтобы было привычнее)
    return (double)ms / 1000.0;
}

// -------------------------------
// Я делаю main, где генерирую массивы 10 000 и 100 000,
// сортирую на GPU и вывожу время + проверку.
// -------------------------------
int main() {
    // Я создаю генератор случайных чисел
    std::mt19937 rng((unsigned)time(nullptr));
    // Я задаю диапазон значений
    std::uniform_int_distribution<int> dist(0, 1000000);

    // Я создаю два размера массивов, которые просили в задании
    vector<int> sizes = {10000, 100000};

    // Я прохожусь по каждому размеру
    for (int n : sizes) {
        // Я создаю массив нужного размера
        vector<int> a(n);

        // Я заполняю массив случайными числами
        for (int i = 0; i < n; i++) a[i] = dist(rng);

        // Я запускаю сортировку на GPU и получаю время
        double t_gpu = gpu_merge_sort(a);

        // Я проверяю, что массив реально отсортирован
        bool ok = std::is_sorted(a.begin(), a.end());

        // Я печатаю результаты
        cout << "N = " << n << " | GPU merge sort time = " << t_gpu << " sec"
             << " | sorted = " << (ok ? "yes" : "no") << endl;
    }

    return 0;
}
