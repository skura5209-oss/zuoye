# 1-Docker的安装

## 1.1 认识Docker

![](images/page_0_image_2.jpg)

logo是一个巨鲸，它上面托运了很多集装箱，鲸鱼就是一艘货轮，相当于是一个平台，鲸鱼上面的集装箱就是容器。集装箱容器里面装的就是各种东西，相当于不同的项目，而且集装箱与集装箱之间没有任何联系，它们是相互隔离的。

Docker 是一个开源的应用容器引擎，让开发者可以打包他们的应用以及依赖包到一个可移植的容

器中，然后发布到任何流行的 Linux 机器上。Docker是一个重新定义了程序开发测试、交付和部署过程的开放平台，Docker则可以称为构建一次，到处运行，这就是Docker提出的"Build once，Run anywhere"。

仓库镜像容器之间的关系鲸鱼 —— docker

## 集装箱 —— container

container 是来自于 image 模板！

可以简单理解为: 镜像image就是类， 容器container就是对象

![](images/page_0_image_10.jpg)

## 1.2 配置 Docker Desktop 环境

因为docker desktop 是可以部署在windows 上来运行docker的应用服务的，其基于windows 的 Hyper-V服务和WSL2内核的Windows上创建一个子系统（linux）,从而实现其在windows上运行docker。所以电脑上需要开启Hyper-V服务，和安装WSL2。

开启Hyper-V 服务:控制面板—程序—程序和功能—启动或关闭Windows功能中勾选【Hyper-V】和【容器】选项。

配置完毕后，重启电脑

参考资料

## [https://blog.csdn.net/GoodburghCottage/article/details/131413312](https://blog.csdn.net/GoodburghCottage/article/details/131413312)

## 2-基本操作2.1 镜像加速

## [https://cr.console.aliyun.com/cn-hangzhou/instances/mirrors](https://cr.console.aliyun.com/cn-hangzhou/instances/mirrors)

```txt
{
  "builder": {
    "gc": {
      "defaultKeepStorage": "20GB",
      "enabled": true
    }
  },
  "experimental": false,
  "features": {
    "buildkit": true
  },
  "registry-mirrors": [
    "https://xxxx.mirror.aliyuncs.com"
  ]
}
```

## 2.2 地址

**Docker Hub 的官方唯一地址是:**[**https://hub.docker.com/**](https://hub.docker.com/)。这是全球最大的公共容器镜像仓库，由 Docker 公司官方维护，所有标准的 <u>docker pull</u> 命令默认都从这里拉取镜像。

<u>其他的</u> **是一个第三方镜像加速站**。它的出现，主要是因为在国内网络环境下，直接访问 Docker Hub 官方源可能会速度较慢或连接不稳定。因此，会有个人或组织架设这类镜像代理服务来帮助加速。但这类第三方站点**并非官方服务**，其稳定性和可用性无法保证。有些列表已将其标记为“测试不可用”或“已失效”。

## 2.2 拉取镜像

管理员身份打开PowerShell，

## python:3.9.19-slim-bookworm

只包含最基本的 Python 运行环境，体积小巧docker pull 镜像名docker pull python:3.9.19-slim-bookworm

## 2.3 查找镜像

docker search python

## 2.4 删除镜像

docker rmi hello-world

## 3 容器的使用3.1 启动容器

docker run -it 镜像名

\# docker run -d -gps '"device:0,1"' -p 外部端口:容器端口 --name 容器名 镜像名docker run -d --gpus '"device=0,1"' -p 3366:22 --name dl05 10bca1a16560 docker run -d --gpus '"device=0"' -p 8801:22 --name student\_1 6fa3d61689f2

## 3.2 进入容器

## 进入容器

## 在使用 -d 参数时，容器启动后会进入后台。此时想要进入容器，可以通过以下指令进入:

docker attach

docker exec:推荐大家使用 docker exec 命令，因为此命令会退出容器终端，但不会导致容器的停止。docker exec -it 容器id

docker run -itd 镜像名/镜像id docker run -itd 196d79f7c614

## # 端口启动容器

docker run -it --name pytorch -p 8866:22 26551f1051e7

PS C:\WINDOWS\system32> ssh root@127.0.0.1 -p 8866

## 3.3 停止容器

docker stop [容器名称或ID]

## 3.4 删除容器

docker rm [容器名称或ID]

## 3.5 将容器打包将其导出为一个镜像

以便在其他地方部署或分享。以下是一个简单的步骤:

1. **停止容器**: 如果容器正在运行，首先停止它。您可以使用以下命令:

docker stop [容器名称或ID]

2. **保存容器状态为镜像**: 使用 <u>docker commit</u> 命令将容器的当前状态保存为一个新的镜像。假设您的容器名称是 <u>my\_container</u> ，您可以使用以下命令:

docker commit my\_container my\_image:tag

其中 <u>my\_image</u> 是您为镜像指定的名称， tag 是镜像的版本标签。

3. **导出镜像为文件**: 使用 <u>docker save</u> 命令将镜像保存为一个文件。例如:

这将创建一个名为 <u>my\_image.tar</u> 的文件，其中包含您的镜像。现在，您可以将 <u>my\_image.tar</u> 文件分享给其他人，或者在其他地方部署该镜像。要在另一台计算机上导入并运行该镜像，您可以使用 <u>docker load</u> 命令:

然后，您可以像运行任何其他镜像一样启动容器:

这将在新的Docker容器中运行您打包的镜像。

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">docker save -o my\_image.tar my\_image:tag</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">docker load -i my\_image.tar</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">docker run -d my\_image:tag</span></small>

## 4 推送本地镜像到阿里云镜像服务4.1 注册

## [https://cr.console.aliyun.com/cn-hangzhou/instances/mirrors](https://cr.console.aliyun.com/cn-hangzhou/instances/mirrors)

## 4.2 登录

将镜像推送到Registry \$ docker login --username=aliyun5577420248 registry.cn-hangzhou.aliyuncs.com \$ docker tag [ImageId] registry.cn-hangzhou.aliyuncs.com/sunny\_ai/dl:[镜像版本号] \$ docker push registry.cn-hangzhou.aliyuncs.com/sunny\_ai/dl:[镜像版本号]

## 4.3 打标签

docker tag [ImageId] registry.cn-hangzhou.aliyuncs.com/sunny\_ai/dl:[镜像版本号]

## 4.4 推送

\$ docker push registry.cn-hangzhou.aliyuncs.com/sunny\_ai/dl:[镜像版本号]

## 4.5 拉取镜像

docker pull registry.cn-hangzhou.aliyuncs.com/sunny\_ai/dl:[镜像版本号]

## 5 目录挂载5.1 解决的问题

在 Docker 中，目录挂载是指将主机的文件系统目录挂载到容器中的特定路径上。这种做法可以解决以下几个问题:

1. **数据持久性:** 默认情况下，Docker 容器中的文件系统是临时的，容器停止后，其中的数据会丢失。通过目录挂载，可以将主机上的目录挂载到容器中，使得容器中的数据在容器停止后仍然存在于主机上，从而实现数据的持久化存储。

2. **容器间数据共享:** 在多个容器之间共享数据是很常见的需求。通过将主机上的目录挂载到多个容器中，可以实现容器间的数据共享，使得它们可以访问同一个数据源，方便了容器间的通信和协作。

3. **配置文件的更新:** 有时候需要在容器运行时更新配置文件或其他静态文件，而不希望重新构建镜像。通过目录挂载，可以将主机上的目录挂载到容器中，从而可以在容器运行时直接修改主机上的文件，实现配置文件的动态更新。

4. **开发和调试:** 在开发过程中，需要频繁地修改代码和文件，并在容器中测试。通过目录挂载，可以将本地开发环境中的代码目录挂载到容器中，实时反映代码变化，方便开发和调试。