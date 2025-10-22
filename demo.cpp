#include <iostream>
#include <vector>
#include <numeric>

int main() {
    std::cout << "C++ Demo Program\n" << std::endl;

    // Vector operations
    std::vector<int> numbers = {1, 2, 3, 4, 5};
    int sum = std::accumulate(numbers.begin(), numbers.end(), 0);

    std::cout << "Sum of {1, 2, 3, 4, 5} = " << sum << std::endl;

    // Simple loop
    std::cout << "\nSquares:" << std::endl;
    for (int i = 1; i <= 5; i++) {
        std::cout << i << "^2 = " << i*i << std::endl;
    }

    return 0;
}
