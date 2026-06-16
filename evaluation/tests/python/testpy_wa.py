def two_sum_wrong(nums, target):
    for i in range(len(nums)):
        for j in range(i + 2, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
    return []

nums = [2, 7, 11, 15]
target = 9
result = two_sum_wrong(nums, target)
assert result == [0, 1] 