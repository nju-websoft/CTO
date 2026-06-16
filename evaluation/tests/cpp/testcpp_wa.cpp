#include <iostream>
#include <vector>
#include <cassert>

std::vector<int> twoSum(const std::vector<int>& nums, int target) {
    for (int i = 0; i < nums.size(); ++i) {
        for (int j = i + 1; j < nums.size(); ++j) {
            if (nums[i] + nums[j] != target) {
                return {i, j};
            }
        }
    }
    return {};
}

int main() {
    std::vector<int> nums1 = {2, 7, 11, 15};
    int target1 = 9;
    std::vector<int> result1 = twoSum(nums1, target1);
    assert(result1 == std::vector<int>({0, 1}));

    std::vector<int> nums2 = {3, 2, 4};
    int target2 = 6;
    std::vector<int> result2 = twoSum(nums2, target2);
    assert(result2 == std::vector<int>({1, 2}));

    std::vector<int> nums3 = {3, 3};
    int target3 = 6;
    std::vector<int> result3 = twoSum(nums3, target3);
    assert(result3 == std::vector<int>({0, 1}));

    return 0;
}