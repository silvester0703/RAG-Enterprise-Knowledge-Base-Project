import asyncio
import time


async def test1():
    print("A0001")
    await asyncio.sleep(1)
    return "A001"

async def test2():
    print("A0002")
    await asyncio.sleep(2)
    return "A002"

async def test3():
    print("A0003")
    await asyncio.sleep(3)
    return "A003"

async def test4():
    print("A0004")
    await asyncio.sleep(4)
    return "A004"

async def main():
    start = time.perf_counter()
    # 异步|同步
    # a1 = await test1()
    # a2 = await test2()
    # a3 = await test3()
    # a4 = await test4()

    # 在单线程中：通过事件循环进行异步切换，实现四个协程“同时”执行
    a1,a2,a3,a4 = await asyncio.gather(test1(),test2(),test3(),test4())
    print(a1,a2,a3,a4)
    end = time.perf_counter()
    print(f"总耗时: {end - start:0.4f} seconds")

if __name__ == "__main__":
    asyncio.run(main())