from sqlalchemy.util import await_only

import asyncio
async def test():
    print("Hello World!")
    print("This is a test")
    return "123456"

async def main():
    a = test()  # 协程对象，并没有执行该函数
    print(a)
    # 那么如何执行该协程对象呢？
    # 需要使用事件循环Event Loop来执行协程对象
    # import asyncio
    # result = asyncio.run(a) #执行协程对象
    # print(result)

    result = await a
    print(result)

if __name__ == "__main__":
    asyncio.run(main())