# UM FSKTM × Monash Malaysia SoIT — 导师名单与招生细则核对报告

- 核对日期：2026-10-01
- 核对方式：仅以官方站点 + 近两年（2024-01-01 起）论文数据为准，逐条标注来源
- 缺口均在文末「待核实项」列出，未做推测填充

## 0. 数据来源与可信度

| 来源 | 地址 | 抓取状态 |
| --- | --- | --- |
| UM FSKTM 院系/系所页 | `fsktm.um.edu.my/department-of-*`、`/multimedia-unit` | 200，页面自身标注 Last Update 2026-09-03 |
| UM FSKTM 管理与招生页 | `fsktm.um.edu.my/management`、`/postgraduate-programme`、`/doctor-of-philosophy-ph-d`、`/master-of-computer-science-research` | 200，Last Update 2026-08-27 |
| UM 入学要求原件 | `study.um.edu.my/.../FSKTM SYARAT KEMASUKAN KEDOKTORAN_2025.2026.pdf`（博士）、`fsktm.um.edu.my/fsktm/doc/postgraduate/masterentryreq.pdf`（硕士） | 200，ARC 参考日期 2025-03-28 |
| UM 学费原件 | `fsktm.um.edu.my/fsktm/doc/postgraduate/fees/Fees_PG_C.pdf`（公民）、`Fees_PG_NC.pdf`（非公民） | 200，适用 2026/2027 学年 |
| Monash 马来西亚 SoIT | `monash.edu.my/it/staff/academic`、`/it/research/soit-researchers`、`/it/research/our-research`、`/it/welcome/about-us` | 200，staff 页标注 Last updated 2026-09-15 |
| Monash 招生与奖学金 | `monash.edu.my/study/postgraduate-and-research/information-technology/phd`、`/fees`、`/student-services/financial-assistance/...` | 200 |
| Monash 组织架构图 | `.../SIT-Org-Chart-20260717.pdf` | 200，文件名即 2026-07-17 版 |
| 近两年论文 | OpenAlex API（`from_publication_date:2024-01-01`）+ Semantic Scholar Graph API | 34 位 UM + 20 位 Monash 学者已解析 |

两个可用性说明，会影响你后续自己复核：

- `monash.edu.my` 全站有 Cloudflare 挑战，**必须带完整浏览器请求头**（Accept / Accept-Language / Sec-Fetch-*）才能拿到 200；裸 `curl` 会得到 403 的 "Just a moment..." 页面。
- OpenAlex 的匿名免费额度当天已被本次核对用尽，报错文案是误导性的 "unescaped comma"，实际是 `Rate limit exceeded`。若干条 Monash 数据因此改用 Semantic Scholar 补齐。

## 1. 院系结构对比

### 1.1 Universiti Malaya — Faculty of Computer Science and Information Technology (FSKTM)

四个系 + 一个教学单位，全部为官方现行结构：

| 单位 | 负责人 | 官方定位 |
| --- | --- | --- |
| Department of Artificial Intelligence | Dr. Muhammad Shahreeza Safiruz Kassim | AI 本科/硕士/研究 |
| Department of Computer System & Technology | Assoc. Prof. Dr. Amirrudin Kamsin | 系统、网络、安全 |
| Department of Software Engineering | Dr. Asmiza Abdul Sani | 软件工程 |
| Department of Information Systems | Dr. Hoo Wai Lam | 信息系统、数据科学 |
| Multimedia Unit | Mdm. Mas Idayu Md. Sabri | 多媒体教学 |

学院管理层（2026 年现行）：

- Deputy Dean (Postgraduate)：Dr. Ong Sim Ying
- Deputy Dean (Undergraduate)：Prof. Dr. Nor Liyana Mohd Shuib
- Deputy Dean (Research)：Assoc. Prof. Dr. Saaidal Razalli Azzuhri
- Deputy Dean (Student Affairs)：Dr. Erma Rahayu Mohd Faizal Abdullah
- Deputy Dean (Development)：Prof. Dr. Siti Hafizah Ab Hamid
- PhD Programme Coordinator：Prof. Dr. Ainuddin Wahid Abdul Wahab（`ainuddin@um.edu.my`，+603 7967 6383）
- Master of Computer Science (Research) Coordinator：Ts. Dr. Siti Nurliana Jamalai @ Jamali（`siti.nurliana@um.edu.my`）

> 院长（Dean）姓名未能在官网抓到：`/introduction` 为空壳页（内容由 JS 渲染），`um.edu.my/deans-directors` 返回 404。仅有院务邮箱 `dekan_fsktm@um.edu.my`。此项列入待核实。

### 1.2 Monash University Malaysia — School of Information Technology (SoIT)

SoIT 是 Monash 马来西亚的一个 School（不是 Faculty），研究上归属 Monash IT 的四个 faculty 级 cluster：

- Data Science and Artificial Intelligence（下设 Agents and Decision-Making、Temporal Analytics Lab、Machine Learning、Optimisation、Vision and Language）
- Human-Centred Computing（Action Lab、Creative Technologies、Digital Transformation、Education and Analytics、Embodied Visualisation、Emerging Technologies、Human Centred AI）
- Software Systems and Cybersecurity（Cybersecurity、Databases and Distributed Systems、Software Engineering）
- Information Empowered Communities

SoIT 官方自述的三大研究主题（`/it/research/our-research`）：

- **Artificial Intelligence** — 算法与数学/机器学习理论结合，覆盖 Computer Vision、NLP、Medical Imaging、Business Intelligence
- **Cyber Security** — 攻击防护与攻防技术，近期含 stealth、hidden emotions、invisible motions、fake fingers
- **Computing** — 算法过程、系统架构与交互技术，覆盖 AR/VR、智能教育环境、医疗平台、参与式研究框架

管理层（SoIT Organisation Chart 2026-07-17 版 + 官网 Management 页）：

| 角色 | 姓名 |
| --- | --- |
| Head of School | Prof. Anthony Guo |
| Deputy Head of School | Prof. Ir. Dr. Raphaël Phan |
| Deputy Head of School (Research) | Prof. Wong Kok Sheik |
| Deputy Head of School (Education) | Assoc. Prof. Vishnu Monn Baskaran |
| Associate Head of School (Graduate Research) | Assoc. Prof. Soon Lay Ki |
| Senior School Manager | Mr. Pratheeban Krishnan |
| Director of Innovation and Enterprise | Prof. Ramakrishnan |
| Director of Engagement & Impact | Dr. Yam Wai Keat |
| Director of Learning & Teaching | Dr. Lim Wern Han |
| Industry Engagement Coordinator | Dr. Ganesh Krishnasamy |

## 2. UM FSKTM 导师名单（按系，官方页面）

职衔按官网原文；「近两年方向」来自 2024-01-01 起的论文主题聚合，仅作方向印证，不代表全部工作。

### 2.1 Department of Artificial Intelligence

| 姓名 | 职衔 | 邮箱 | 近两年方向（论文印证） |
| --- | --- | --- | --- |
| Dr. Muhammad Shahreeza Safiruz Kassim | Head of Department | `shahreeza@um.edu.my` | — |
| Prof. Ir. Dr. Chan Chee Seng | Professor | `cs.chan@um.edu.my` | 多模态情感因果、Human-Object Interaction 编辑、情感/观点挖掘、隐私保护数据 |
| Prof. Dr. Loo Chu Kiong | Professor | `ckloo.um@um.edu.my` | 储备池计算/神经网络、域自适应与少样本、拓扑与几何数据分析 |
| Assoc. Prof. Dr. Norisma Idris | Associate Professor | `norisma@um.edu.my` | 虚假信息与仇恨言论检测、多模态机器学习、AI 课程与技能抽取 |
| Assoc. Prof. Ts. Dr. Aznul Qalid Md Sabri | Associate Professor | `aznulqalid@um.edu.my` | 弱监督视频异常检测、入侵检测、智慧农业 |
| Dr. Erma Rahayu Mohd Faizal Abdullah | Senior Lecturer | `erma@um.edu.my` | 医学图像/AI 医疗（OpenAlex 命中较少） |
| Dr. Liew Wei Shiung | Senior Lecturer | `liew.wei.shiung.phd@um.edu.my` | — |
| Dr. Lim Chee Kau | Senior Lecturer | `limck@um.edu.my` | — |
| Dr. Mohamed N. M. Lubani | Senior Lecturer | `lubani@um.edu.my` | — |
| Dr. Narsimlu Kemsaram | Senior Lecturer | `narsimlu.kemsaram@um.edu.my` | — |
| Dr. Nurul Japar | Senior Lecturer | `nuruljapar@um.edu.my` | — |
| Dr. Saw Shier Nee | Senior Lecturer | `sawsn@um.edu.my` | 视网膜影像分析、AI 癌症检测、多语言健康信息 LLM 评测 |
| Dr. Shapla Khanam | Senior Lecturer | `shapla.k@um.edu.my` | — |
| Dr. Unaizah Hanum Obaidellah | Senior Lecturer | `unaizah@um.edu.my` | — |
| Dr. Uzair Ishtiaq | Senior Lecturer | `uzair@um.edu.my` | — |
| Dr. Woo Chaw Seng | Senior Lecturer | `cswoo@um.edu.my` | 机器人/传感器定位、YOLO 目标检测、智慧农业 |
| Dr. Zainab Malik | Senior Lecturer | `zainabmalik@um.edu.my` | — |
| Dr. Zati Hakim Azizul Hasan | Senior Lecturer | `zati@um.edu.my` | — |

### 2.2 Department of Computer System & Technology

| 姓名 | 职衔 | 邮箱 | 近两年方向（论文印证） |
| --- | --- | --- | --- |
| Assoc. Prof. Dr. Amirrudin Kamsin | Head of Department | `ketua_fsktmstk@um.edu.my` | 教育游戏与游戏化、情感分析、在线学习分析、Web 应用安全 |
| Honorary Prof. Dr. Abdullah Gani | Honorary Professor | `abdullah@um.edu.my` | 量子计算算法与架构（近两年最主要方向）、流量预测、网络安全 |
| Prof. Ts. Dr. Miss Laiha Mat Kiah | Professor | `misslaiha@um.edu.my` | 区块链安全与信任管理、信息与网络安全、车联网 |
| Prof. Ts. Dr. Rafidah Md Noor | Professor | `fidah@um.edu.my` | MIMO 优化、区块链、VANET、固废管理 |
| Prof. Ts. Dr. Nor Badrul Anuar Juma'at | Professor | `badrul@um.edu.my` | 网络流量分类（可解释 AI + 模型压缩）、入侵检测、电子投票安全 |
| Prof. Dr. Mohd Yamani Idna Idris | Professor | `yamani@um.edu.my` | 入侵检测、恶意软件检测、AutoML 可复现性、遥感农业 |
| Prof. Dr. Por Lip Yee | Professor | `porlip@um.edu.my` | 量子计算、区块链、自动驾驶安全、IoT/边缘计算 |
| Assoc. Prof. Dr. Ling Teck Chaw | Associate Professor | `tchaw@um.edu.my` | 2024+ 无 OpenAlex 记录，方向待核实 |
| Assoc. Prof. Dr. Ang Tan Fong | Associate Professor | `angtf@um.edu.my` | AI 癌症检测、IoT/边缘、远程医疗、SDN/5G、DDoS 检测与缓解 |
| Assoc. Prof. Dr. Rosli Salleh | Associate Professor | `rosli_salleh@um.edu.my` | 区块链与去中心化身份（Web 3.0）、访问控制与信任 |
| Assoc. Prof. Dr. Tey Kok Soon | Associate Professor | `koksoon@um.edu.my` | 混合可再生能源系统、电池技术、无线输能、光伏/光热 |
| Assoc. Prof. Dr. Ismail Ahmedy | Associate Professor | `ismailahmedy@um.edu.my` | 5G 自组织网络切换优化、节能 WSN、UAV、IoT+AI |
| Assoc. Prof. Dr. Saaidal Razalli Azzuhri | Associate Professor（科研副院长） | `saaidal@um.edu.my` | 区块链安全、隐私保护数据、MIMO、金融科技、可解释医疗 ML |
| Dr. Atif Mahmood | Senior Lecturer | `atif_mahmood@um.edu.my` | — |
| Dr. Bryan Raj a/l Peter Jabaraj | Senior Lecturer | `bryanraj15@um.edu.my` | — |
| Dr. Burhan Ul Islam Khan | Senior Lecturer | `burhankhan@um.edu.my` | — |
| Ts. Dr. Muhammad Faiz Mohd Zaki | Senior Lecturer | `faizzaki@um.edu.my` | — |
| Dr. Muhammad Nur Firdaus Sahran | Senior Lecturer | `firdaussahran@um.edu.my` | — |
| Dr. Sarah Al-Shareeda | Senior Lecturer | `salshareeda@um.edu.my` | — |
| Emran Mohd Tamil | Senior Lecturer | `emran@um.edu.my` | 2024+ 无 OpenAlex 记录 |
| Fazidah Othman | Senior Lecturer | `fazidah@um.edu.my` | 2024+ 无 OpenAlex 记录 |
| Noorzaily Mohamed Noor | Senior Lecturer | `zaily@um.edu.my` | 2024+ 无 OpenAlex 记录 |

### 2.3 Department of Software Engineering

| 姓名 | 职衔 | 邮箱 | 近两年方向（论文印证） |
| --- | --- | --- | --- |
| Dr. Asmiza Abdul Sani | Head of Department | `asmiza@um.edu.my` | — |
| Prof. Dr. Chiew Thiam Kian | Professor | `tkchiew@um.edu.my` | mHealth 应用（HIV 自我照护）、疼痛管理、医学教育创新 |
| Prof. Dr. Siti Hafizah Ab Hamid | Professor（发展副院长） | `sitihafizah@um.edu.my` | 复合事件生成与早期预警、软件工程、ML/NLP 精神健康筛查 |
| Assoc. Prof. Ts. Dr. Mumtaz Begum Peer Mustafa | Associate Professor | `mumtaz@um.edu.my` | 语音与音频处理、方面级情感分析（LLM）、WSN-IoT 安全、手势识别 |
| Assoc. Prof. Dr. Raja Jamilah Raja Yusof | Associate Professor | `rjry@um.edu.my` | 编程教育、学习干预、垃圾/钓鱼邮件检测 |
| Dr. Adeleh Asemi Zavareh | Senior Lecturer | `adeleh@um.edu.my` | — |
| Dr. Chiam Yin Kia | Senior Lecturer | `yinkia@um.edu.my` | 可解释 AI、医疗 ML（PCI 术后死亡率预测）、观点挖掘 |
| Dr. Hema Subramaniam | Senior Lecturer | `hema@um.edu.my` | — |
| Dr. Mohamad Hazim Md Hanif | Senior Lecturer | `hazimhanif@um.edu.my` | — |
| Dr. Nazean Jomhari | Senior Lecturer | `nazean@um.edu.my` | — |
| Dr. Nur Nasuha Mohd Daud | Senior Lecturer | `nasuha@um.edu.my` | — |
| Dr. Ong Sim Ying | Senior Lecturer（研究生副院长） | `simying.ong@um.edu.my` | 隐写与水印、数据隐藏的完全保真性 |
| Ts. Dr. Siti Nurliana Jamalai @ Jamali | Senior Lecturer | `siti.nurliana@um.edu.my` | — |
| Dr. Su Moon Ting | Senior Lecturer | `smting@um.edu.my` | — |
| Dr. Uzair Iqbal | Senior Lecturer | `uzairiqbal@um.edu.my` | — |

### 2.4 Department of Information Systems

| 姓名 | 职衔 | 邮箱 | 近两年方向（论文印证） |
| --- | --- | --- | --- |
| Dr. Hoo Wai Lam | Head of Department | `wlhoo@um.edu.my` | — |
| Prof. Dr. Teh Ying Wah | Professor | `tehyw@um.edu.my` | 脑电/BCI、用户认证安全、肺结节分类（LIME 可解释） |
| Prof. Dr. Nor Liyana Mohd Shuib | Professor（本科副院长） | `liyanashuib@um.edu.my` | AI 医疗与教育、学习分析、COVID-19 AI 诊断、移动学习 |
| Prof. Ts. Dr. Vimala Balakrishnan | Professor | `vimala.balakrishnan@um.edu.my` | 情绪识别、深度伪造传播、网络犯罪、股票预测、HIV 干预 |
| Prof. Ts. Dr. Sri Devi Ravana | Professor | `sdevi@um.edu.my` | 文本/文档分类、检索评价与公平性、主题建模 |
| Assoc. Prof. Dr. Azah Anir Norman | Associate Professor | `azahnorman@um.edu.my` | 信息与网络安全、区块链与数字知识产权、数字转型 |
| Assoc. Prof. Dr. Kasturi Dewi Varathan | Associate Professor | `kasturi@um.edu.my` | 情感分析、精神障碍文本预测、深静脉血栓 ML 预测 |
| Assoc. Prof. Dr. Maizatul Akmar Ismail | Associate Professor | `maizatul@um.edu.my` | AI 医疗与教育、心理健康、MOOC 学习者分类、航线优化 |
| Assoc. Prof. Dr. Norjihan Abdul Ghani | Associate Professor | `norjihan@um.edu.my` | 技术采纳行为、IoT 设备认证（FHIR 集成）、边缘计算身份加密、PUF |
| Assoc. Prof. Dr. Suraya Hamid | Associate Professor | `suraya_hamid@um.edu.my` | 网络欺凌、教育游戏化、IoT 安全、FinTech 安全的人文视角 |
| Assoc. Prof. Dr. Tutut Herawan | Associate Professor | `tutut@um.edu.my` | — |
| Dr. Fairuz Amalina Narudin | Senior Lecturer | `fairuz.amalina@um.edu.my` | — |
| Ts. Dr. Mohd Shahrul Nizam Mohd Danuri | Senior Lecturer | `msnizam@um.edu.my` | — |
| Dr. Shahrizal Ahmad Rosli | Senior Lecturer | `shahrilzalar@um.edu.my` | — |
| Ts. Dr. Tarak Nandy | Senior Lecturer | `taraknandy@um.edu.my` | — |

### 2.5 Multimedia Unit

| 姓名 | 角色 | 邮箱 |
| --- | --- | --- |
| Mdm. Mas Idayu Md. Sabri | Head of Unit | `ku_fsktmmm@um.edu.my` |

## 3. Monash Malaysia SoIT 导师名单（官方 staff 页）

官方 `/it/staff/academic` 按职级分组（名单由页面内嵌的 Pure researcher 查询字段解析得出，共 49 人）。

### 3.1 Professors（2）
| 姓名 | 邮箱 | 官方/论文印证方向 |
| --- | --- | --- |
| Prof. Ir. Dr. Raphaël Phan（Deputy Head of School） | `raphael.phan@monash.edu` | Security & Malicious AI；多媒体安全 |
| Prof. Wong Kok Sheik（DHOS-Research） | `wong.koksheik@monash.edu` | Multimedia security；数据隐藏/可逆水印、多组学图神经网络 |

### 3.2 Associate Professors（7）
| 姓名 | 邮箱 | 方向 |
| --- | --- | --- |
| Assoc. Prof. Vishnu Monn Baskaran（DHOS-Education） | `Vishnu.Monn@monash.edu` | Surveillance analytics；脉冲神经网络视觉 Transformer、UAV/车辆路径 Transformer |
| Assoc. Prof. Wong Wai Peng | `waipeng.wong@monash.edu` | Machine Learning；供应链与水文预测（跨学科运筹） |
| Assoc. Prof. Ting Chee Ming | `Ting.CheeMing@monash.edu` | Biomedical machine learning |
| Assoc. Prof. Soon Lay Ki（AHOS-Graduate Research） | `soon.layki@monash.edu` | Data Science: Data mining；法律文本推理、情感识别、可信研究平台 |
| Assoc. Prof. Tan Chee Keong | `tan.cheekeong@monash.edu` | 软件工程（BSE Course Director） |
| Assoc. Prof. Teoh Wei Lin | `WeiLin.Teoh@monash.edu` | 统计/数据科学 |
| Assoc. Prof. Poh Geong Sen | `geongsen.poh@monash.edu` | 密码学与隐私；联邦学习安全聚合 |

### 3.3 Senior Lecturers（10）
| 姓名 | 邮箱 | 方向 |
| --- | --- | --- |
| Dr. Lim Chern Hong | `Lim.ChernHong@monash.edu` | AI: Deep learning；MDS Course Coordinator、Postgraduate Course Director |
| Dr. Muhammad Fermi Pasha | `Muhammad.FermiPasha@monash.edu` | Digital health；推荐系统、微表情数据集、BCS Course Coordinator |
| Dr. Lim Wern Han | `lim.wern.han@monash.edu` | Data Science: Social graphs；情感感知对话、AAAI/EACL 论文 |
| Dr. Lim Mei Kuan | `Lim.MeiKuan@monash.edu` | AI: Video analytics；手语识别/翻译、软件复用预测 |
| Dr. Ong Huey Fang | `ong.hueyfang@monash.edu` | Biomedical machine learning；BCS in AI / Data Science Course Coordinator |
| Dr. Sheila Ilangovan | `sheila.ilangovan@monash.edu` | — |
| Dr. Ganesh Krishnasamy | `ganesh.krishnasamy@monash.edu` | AI: Machine learning；扩散规划器蒸馏、驾驶场景分割、体育视频 |
| Dr. Yam Wai Keat | `yam.waikeat@monash.edu` | Director of Engagement & Impact |
| Dr. Nik Nailah Abdullah | `Nik.Nailah@monash.edu` | Digital health；社会技术系统 |
| Dr. Ting Fung Fung | `Ting.Fung@monash.edu` | Biomedical machine learning；Year 1 Undergraduate Coordinator |

### 3.4 Lecturers（18）
| 姓名 | 邮箱 | 方向 |
| --- | --- | --- |
| Dr. Lillian Wang | `lillian.wang@monash.edu` | E Learning |
| Dr. Fuad Noman | `Fuad.Noman@monash.edu` | AI: Machine learning；多模态超图自编码器、脑连接分析、生物医学影像 |
| Dr. Mohd Fikree Hassan | `MohdFikree.Hassan@monash.edu` | AI: Machine learning |
| Dr. Adamu Muhammad Buhari | `AdamuMuhammad.Buhari@monash.edu` | AI: Internet of Things |
| Dr. Arghya Pal | `arghya.pal@monash.edu` | AI: Deep Learning（并见精神医学交叉论文） |
| Dr. Sailaja Rajanala | `Sailaja.Rajanala@monash.edu` | AI: Machine learning |
| Dr. Leong Shu Min | `Leong.shumin@monash.edu` | AI: Facial Analysis |
| Dr. Asad Malik | `Asad.Malik@monash.edu` | Multimedia Security；联邦学习与雾计算、数字孪生任务卸载 |
| Dr. Tag Alshehri | `tag.alshehri@monash.edu` | E Learning |
| Dr. Tan Mei Sze | `tan.meisze@monash.edu` | Digital Health |
| Dr. Lim Ji Tyan | `lim.jityan@monash.edu` | — |
| Dr. Sanoop Mallissery | `Sanoop.Mallissery@monash.edu` | — |
| Dr. Mohammad Asaduzzaman Rasel | `MohammadAsaduzzaman.Rasel@monash.edu` | — |
| Dr. Rayana Sanzana | `Rayana.Sanzana@monash.edu` | — |
| Dr. Abdul Rafae | `abdul.rafae@monash.edu` | — |
| Dr. Sharana Dharshikgan | `sharana.dharshikgan@monash.edu` | — |
| Dr. Choong Pak Shen | `pakshen.choong@monash.edu` | — |
| Dr. Dilshani Mallikarachchi | `Dilshani.Mallikarachchi1@monash.edu` | — |

### 3.5 Teaching Fellows（4）
Soo Wooi King（`Soo.WooiKing@monash.edu`）、Moganavatsala Jeevanantham、Natalia Ahmed、Tan Choon Ling

### 3.6 Assistant Lecturers（7）
Nadiah Mohamad Sofian、Umi Syamimi Saadon、Wee Chyanna、Tan Yong Xuan、Siti Nabilah、Chan Jia Zheng、Pavitra Gobalakrishnan

### 3.7 Research Fellows（1）
MohanRaj Chanthran（`MohanRaj.Chanthran@monash.edu`）

### 3.8 SoIT 官网研究方向速查表（`/it/research/soit-researchers`）

这是官方给出的「人—方向」对应，比职级表更适合筛导师：

| 姓名 | 官网标注方向 |
| --- | --- |
| Prof. KokSheik Wong | Multimedia security |
| Prof. Raphaël Phan | Security & Malicious AI |
| Assoc. Prof. Vishnu Monn | Surveillance analytics |
| Dr. Asad Malik | Multimedia Security |
| Assoc. Prof. Tan Su Wei | AI: Automated Warehouse |
| Dr. Ganesh Krishnasamy | AI: Machine learning |
| Assoc. Prof. Chee-Ming Ting | Biomedical machine learning |
| Dr. Huey-Fang Ong | Biomedical machine learning |
| Assoc. Prof. Chee-Keong Tan | AI: IoT & Beyond 5G |
| Dr. Chern-Hong Lim | AI: Deep learning |
| Dr. Muhammad Fermi Pasha | Digital health |
| Dr. Nik Nailah Abdullah | Digital health |
| Dr. Mei-Kuan Lim | AI: Video analytics |
| Dr. Fuad Noman | AI: Machine learning |
| Dr. Fung-Fung Ting | Biomedical machine learning |
| Dr. Tan Mei Sze | Digital Health |
| Dr. Adamu | AI: Internet of Things |
| Dr. Arghya Pal | AI: Deep Learning |
| Assoc. Prof. Lay-Ki Soon | Data Science: Data mining |
| Dr. Lim Wern Han | Data Science: Social graphs |
| Dr. Fikree | AI: Machine learning |
| Dr. Loo Junn Yong | AI: Deep Learning |
| Dr. Leong Shu Min | AI: Facial Analysis |
| Dr. Sailaja Rajanala | AI: Machine learning |
| Dr. Bisan Alsalibi | AI: Machine learning |
| Dr. Tag Alshehri | E Learning |
| Assoc. Prof. Dr. Wong Wai Peng | Machine Learning |
| Dr. Lillian Wang | E Learning |

> 注意：该页有拼写不一致（如 "Lay-Ki S"、"Adamu"、"Fikree"），且列出的人名与 `/staff/academic` 名单并非完全一一对应（如 Bisan Alsalibi、Tan Su Wei 在 staff 页未出现于同一分组）。以 `/staff/academic` 的职级名单为「在职」依据，以本页为「方向」依据。

## 4. 招生细则

### 4.1 Universiti Malaya — FSKTM 研究生

**学位结构**：授课型（Coursework）、混合型（Mixed Mode）、研究型（Research）三种；博士仅研究型。

| 项目 | 类型 | 代码 |
| --- | --- | --- |
| Master in Data Science | Coursework | SCWWQDFTCV02 |
| Master of Artificial Intelligence | Coursework | SCWWQFFTCV01 |
| Master of Cyber Security | Coursework | SCWWQEFTCV01 |
| Master of Computer Science (Applied Computing) | Mixed Mode | SMMWOAFTCV03 |
| Master of Software Engineering (Software Technology) | Mixed Mode | SMMWOCFTCV03 |
| Master of Computer Science | Research | SRSWMAFTCV03 |
| Doctor of Philosophy | Research | KRSWVAFTCV03 |

**入学要求（ARC 2025-03-28 参考版本）**

博士：
- 研究型硕士；或临床型硕士；或授课/混合型硕士且 CGPA ≥ 3.00
- 授课/混合型硕士 CGPA 2.50–2.99，需满足下列之一：相关领域 ≥1 年工作经验 / 相关领域发表 / 获资助奖学金 / UM 毕业生 / 政府雇员 / 通过 PTj 面试 / 通过 PTj 特别评估
- 学士学位路径：以 APEL.A 资格或其他经评议会批准的资格
- 本科背景要求：计算机科学/信息技术领域、Science stream 的荣誉学士
- 「以既有出版物申请博士」（Prior Publication）另有要求：须为在职大学教师且服务 ≥3 年，或出版物在同行中获认可并经评审委员会认证；且不得已持有研究型博士学位

研究型硕士（Master of Computer Science）：
- 荣誉学士学位，且为计算机科学/信息技术领域
- Data Science 硕士额外放宽：Science stream 荣誉学士 CGPA ≥ 3.30；非 Science 领域（商科与经济、统计与数学、会计与金融）荣誉学士 CGPA ≥ 3.50

**英语要求（FSKTM 全院通用）**

| 考试 | 最低分 |
| --- | --- |
| MUET | B4.0 |
| IELTS (Academic) | 6.0 |
| TOEFL iBT (Centre-based) | 60 |
| TOEFL Essentials (Online) | 8.5 |
| PTE Academic | 59 |
| Cambridge B1 Preliminary / B2 First / C1 Advanced / C2 Proficiency | 169 |

**申请与入学时间**：官网明确「Application and admission are open throughout the year」（全年开放申请与入学），无固定轮次。

**学费（2026/2027 学年，RM）**

| 项目 | 学制（最短） | 公民 Grand Total | 非公民 Grand Total |
| --- | --- | --- | --- |
| Doctor of Philosophy | 6 学期 | 35,055.40 | 86,530.00 |
| Master of Computer Science (Research) | 4 学期 | 21,572.40 | 43,144.80 |
| Master of Computer Science (Applied Computing) | 3 学期（混合型） | 17,530.60 | 43,265.80 |
| Master of Software Engineering (Software Technology) | 3 学期（混合型） | 17,530.60 | 43,265.80 |
| Master in Data Science | 42 学分 | 23,371.00 | 41,663.80 |
| Master of Cyber Security | 43 学分 | 26,460.80 | 48,073.30 |
| Master of Artificial Intelligence | 42 学分 | 25,928.80 | 48,073.00 |

分学期明细（研究型）：

- 博士：第 1 学期含入学费共 15,255.00（非公民）/ 6,425.90（公民），第 2–6 学期各 14,255.00 / 5,725.90
- 研究型硕士：第 1 学期 11,536.20 / 5,918.10，第 2–4 学期各 10,536.20 / 5,218.10

费用免责声明（官方原文要点）：费用可调整；适用于 2026/2027 及之后入学；按最短/常规学制计算；不含住宿费；**不含 6% SST**。

### 4.2 Monash University Malaysia — SoIT 研究生

**学位结构**

| 项目 | 类型 | 时长（全日制） |
| --- | --- | --- |
| Doctor of Philosophy (PhD) | Research | 3–4 年（6–8 学期）；非全日制 6–8 年 |
| Master of Philosophy (MPhil) | Research | 2 年；非全日制 4 年 |
| Master of Artificial Intelligence (MAI) | Coursework | 1.5–2 年（3–4 学期） |
| Master of Business Information Systems (MBIS) | Coursework | 1.5–2 年 |
| Master of Data Science (MDS) | Coursework | 1.5–2 年 |

PhD 认证编号：KPT/JPT (N/0610/8/0004) 08/31 – MQA/SWA17708。

**入学要求（PhD / 研究型）**

- 四年制相关领域学士且含研究论文/项目，整体成绩达荣誉二等甲级（Second Class Honours Division A）或同等；或
- 相关领域硕士且含研究部分（≥ 相当于一年全日制学习的 25%），整体成绩达荣誉二等甲级或同等；或
- 由 Graduate Research Committee (GRC) 认定等同的资格或资格+专业经验组合
- 所有申请人须证明具备独立研究能力

**入学时间（Intake）**：每年四轮 —— **1 月 15 日、5 月 1 日、7 月 15 日、10 月 15 日**（视导师名额而定；受外部资助者可有弹性）

**PhD 研究方向（官网列出）**：Artificial intelligence、Computer vision and pattern recognition、Cybersecurity、Data science、Digital health、Human-machine interaction、Image/video and speech processing、Learning analytics、Machine learning、Mobile networks、Software engineering

**学费（2026 年，RM/年）**

| 项目 | 马来西亚籍 | 国际生 |
| --- | --- | --- |
| PhD | 48,480 | 54,720 |
| MPhil | 48,480 | 54,720 |
| Master of AI / MBIS / MDS（授课型） | 64,080（全程） | 74,160（全程） |

杂费：申请费 RM100（一次性）、注册费 RM200（一次性）、综合设施费 RM100/学期；国际生另需学生签证费用。

> 官方特别提示：自 2025-07-01 起，马来西亚私立高校（含 Monash Malaysia）对国际学生的学费及相关费用加收 **6% 服务税**。

**奖学金与资助（2026 年）**

| 奖学金 | 内容 | 门槛 | 关键时间 |
| --- | --- | --- | --- |
| Graduate Research Excellence Scholarship (GRES) | 全额学费豁免 + 每月 RM2,950 生活津贴；硕士 2 年、博士 3 年 6 个月 | 一等荣誉（H1/H1E） | 四轮：2 月 13 日、4 月 30 日、7 月 31 日、10 月 1 日（2026） |
| Graduate Research Tuition Fee Waiver | 50% / 75% / 100% 学费豁免 | 二等甲级（H2A/H2AE） | 随入学申请一并评估 |
| Global Excellence and Mobility Scholarship (GEMS) | 42 个月资助；马来西亚期间 RM2,950/月，境外（Monash 澳洲 / Monash 印尼 / IIT Bombay）期间 RM8,500/月，最长 9 个月；另 RM9,000 差旅补贴 | 每年 15 个名额 | 2027 入学轮次已开放 |
| Postgraduate Bursaries / Fee Waivers | 助学金与费用减免 | 见官网 | — |

- GRES 受奖者每年须承担最多 240 小时的教学/研究支持工作。
- 奖学金无需单独申请：在提交入学申请时选择奖学金类型即可；GRES 在读生可在第一学年内申请一次。
- 联系：Monash University Malaysia Graduate Research Office，`mum.gro@monash.edu`。
- 官方导师/课题匹配工具：Supervisor Connect — `https://supervisorconnect.it.monash.edu`（可同时按 project 与 supervisor 检索）。

**英语要求**

官网公开的英语分数表明确覆盖「本科与研究生**授课型**课程」：IELTS 6.5（L6.0 / R6.0 / W6.0 / S6.0）、TOEFL iBT 79、TOEFL Essentials 8、PTE 等；自 2026-01-21 起 TOEFL 分数采用新标准，且**不接受 TOEFL iBT Special Home Edition**。

> **研究型（PhD/MPhil）的英语分数线未在该表内单独列出**，需向 SoIT 或 Graduate Research Office 确认。此项列入待核实，勿直接套用授课型分数。

## 5. 两校对比与选择要点

| 维度 | UM FSKTM | Monash Malaysia SoIT |
| --- | --- | --- |
| 单位层级 | 学院（Faculty），4 系 + 1 单位，约 70 位学术人员 | 学院下的 School，4 个研究 cluster，约 49 位学术人员（含教学岗） |
| 招生节奏 | 全年开放，无固定轮次 | 每年 4 轮固定入学（1/5/7/10 月 15 日），奖学金另有 4 个截止日 |
| 博士学费（国际） | RM 86,530（6 学期全程） | RM 54,720/年 × 3–4 年 ≈ RM 164k–219k |
| 博士学费（本地） | RM 35,055.40（6 学期全程） | RM 48,480/年 × 3–4 年 ≈ RM 145k–194k |
| 奖学金形态 | 未见学院层面公开的全额奖学金方案，多为 UM 校级/外部资助 | GRES 全额学费 + RM2,950/月，门槛明确（H1）；另有 50–100% 学费豁免 |
| 英语门槛 | IELTS 6.0 / MUET B4.0 | 授课型 IELTS 6.5；研究型待确认 |
| 方向辨识度 | 系所划分细，区块链/网络安全/量子计算/医疗 AI/教育技术各有强组 | 官方给出「人—方向」映射表，AI 与多媒体安全集中，健康信息学突出 |
| 对国际生的成本优势 | 明显（研究型全程约 RM 4.3 万–8.7 万） | 单位成本高，但奖学金覆盖力度大 |

选导师的实操建议：

1. **先按方向锁定人**，再用论文核对近两年产出，最后联系。UM 侧看第 2 节表格的「近两年方向」列；Monash 侧直接用 3.8 的官方方向表。
2. UM 的博士/研究型硕士联系人是 Prof. Dr. Ainuddin Wahid Abdul Wahab 与 Ts. Dr. Siti Nurliana Jamalai，可先发邮件确认名额与导师匹配。
3. Monash 走 Supervisor Connect 提交流程，且必须在奖学金轮次截止前拿到 HDR offer letter 才会被纳入评审。
4. 有 H1 荣誉学位的话，Monash 的 GRES 性价比显著高于自费；若学位等级为 H2A，则对应 50–100% 学费豁免。

## 6. 待核实项（本次未能从官方源确认）

1. **UM FSKTM 现任院长姓名** —— `/introduction` 为 JS 空壳页，`um.edu.my/deans-directors` 404。需致电 +603-7967 6300 或邮件 `dekan_fsktm@um.edu.my`。
2. **Monash 研究型学位（PhD/MPhil）的最低英语分数** —— 公开分数表只覆盖授课型；研究型需向 `mum.gro@monash.edu` 确认，不要按 6.5 直接套用。
3. **Monash MPhil 时长口径不一致** —— 学费页写「Full-time: 2 years (2 semesters)」，2 年应为 4 学期，疑为官网笔误，建议以录取办口径为准。
4. **Monash SoIT 名单与方向表不完全对齐** —— 方向表出现 Tan Su Wei、Bisan Alsalibi 等未列于 staff 职级页的人名，反之亦然；方向表另有拼写错误（"Lay-Ki S"、"Adamu"、"Fikree"）。以 staff 页为在职依据，方向以方向表为依据。
5. **UM 部分教师近两年论文缺失** —— Ling Teck Chaw、Emran Mohd Tamil、Fazidah Othman、Noorzaily Mohamed Noor 在 OpenAlex 无 2024 年及以后记录，方向未获印证；Emran Mohd Tamil / Fazidah Othman / Noorzaily Mohamed Noor 的官网职衔栏亦未标注职级。
6. **同名人名歧义风险** —— OpenAlex/Semantic Scholar 的作者消歧不完美。例如 Chan Chee Seng 的 last_known_institution 显示为 NTU；Asad Malik 的 h-index 29 可能混入同名研究者；Por Lip Yee 2026 年 44 篇中含大量 "Retraction Note" / "Reproducibility Record" 类条目。用于判断方向可以，用于评估产出量需谨慎。
7. **UM 学费不含 6% SST**，实际支出需另加；Monash 国际生自 2025-07-01 起另加 6% 服务税。两校口径不同，比较时须统一。

## 7. 附：本次核对的中间产物

- 原始页面与 PDF：`D:\wood\raw\`
- 解析后文本：`D:\wood\txt\`
- 论文数据（OpenAlex / Semantic Scholar 原始 JSON）：`D:\wood\oa\`
- 自建工具（HTML→文本、PDF 文本提取含 ToUnicode CMap 解析）：`D:\wood\tools\`
