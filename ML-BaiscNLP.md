###  `author: Zhaoji Wang`

###  `e-mail: zjwang@buaa.edu.cn`


# 文本匹配
## 整体流程
> 百科语料（from: 百度百科爬虫） → 分词（用特定的连接符连接） → 发布语料到服务器上 → 发布jar包到服务器上或服务器打包 → Spark解析 → 训练 → hdfs拉模型回服务器 → 拉本地

## 一、短文本-短文本语义匹配
短文本-短文本的语义匹配在工业界的应用场景非常广泛。例如，在网页搜索中，我们需要度量用户查询 (query) 和网页标题 (web page title) 的语义相关性；在query推荐中，我们需要度量query和其他query之间的相似度。这些场景都会用到短文本-短文本的语义匹配。 由于主题模型在短文本上的效果不太理想，在短文本-短文本匹配任务中词向量的应用比主题模型更为普遍。简单的任务可以使用Word2Vec这种浅层的神经网络模型训练出来的词向量。
比如，query推荐任务中，我们经常要计算两个query的相似度，例如“推荐好看的电影”、“2016年好看的电影”。 通过词向量按位累加的方式，得到这两个query的向量表示之后，可以利用Cosine Similarity来计算两者的相似度。对于较难的短文本-短文本语义匹配任务，则可以考虑引入有监督信号并利用 Deep Structured Semantic Model(DSSM)[5] 或 Convolutional Latent Semantic Model(CLSM)[9] 这些更复杂的神经网络模型进行语义相关性的计算。

### 应用方向：
* 网页搜索（标题）：利用词向量均值作为短文本向量，以Cosine Similarity作为相似度的评价标准
* query推荐：利用词向量均值作为短文本向量，以Cosine Similarity作为相似度的评价标准
* 有监督的特定任务的匹配：加入词向量作为特征组成，采用DSSM等模型有监督学习
## 二、短文本-长文本语义匹配
短文本-长文本语义匹配的应用场景在工业界非常普遍。例如，在搜索引擎中，我们需要计算一个用户查询（query）和一个网页正文（content）的语义相关度。由于query通常较短，而网页content较长，因此query与content的匹配与上文提到的短文本-短文本不同，通常需要使用短文本-长文本语义匹配，以得到更好的匹配效果。在计算相似度的时候，我们规避对短文本直接进行主题映射，而是根据长文本的主题分布，计算该分布生成短文本的其中概率，作为它们之间的相似度：
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/formula1.png)
其中q表示querry，c表示content，w表示TWE模型q中的词，z_{k}表示第k个主题。

### 案例1：文章关键词抽取
在分析文章时，我们往往会抽取一些文档的关键词做标签（tag），这些tag在用户画像和推荐任务中扮演着重要角色。从文档中抽取关键词，常用的方法是利用词的TF和IDF信息，此外，还可利用主题模型，估计一个文档产生单词的概率作为该单词的重要度指标：
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/formula2.png)
其中，d表示文档内容， w表示词， z_{k}表示第k主题。 但由于p(w|z_{k})常被高频词主导，导致一些语义上重要的低频词难以被选为关键词。为了解决上述问题，我们利用TWE训练得到主题和单词的向量表示，再使用公式(3)计算每个词与文档主题的相似度作为衡量语义重要度的指标
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/formula3.png)

### 案例2：用户查询-广告页面相似度
在线广告场景中，我们需要计算用户查询和广告页面的语义相似度。
这时可应用LDA，将广告页面中各个域的文本视为句子，如图3所示（红框内容为句子）。我们首先通过主题模型学习得到广告的主题分布，再使用公式 (1) 计算用户查询和广告页面的语义相似度。该相似度可以作为一维特征，应用在更复杂的排序模型中。
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure3.png)
在图4中，对于query=“婚庆拍摄”，我们对比了不同特征组合的结果。其中左图为Baseline，右图则是引入SentenceLDA相似度（基于SentenceLDA计算query与广告页面的相似度）后得到的结果。可以看出，相比于Baseline，引入新特征后召回的结果更加符合query语义，能更好的满足用户需求。
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure4.png)

### 应用方向：
* 网页（内容）搜索：预先计算文档集在LDA模型下的主题分布，在输入query时搜寻生成此query概率最大的doc
* 有监督的复杂排序模型训练：结合点击数据，将短文本-长文本相似度作为一维特征，加入更复杂的排序模型中（短文本长度对相似度的影响？）。

## 三、长文本-长文本语义匹配
通过使用主题模型，我们可以得到两个长文本的主题分布，再通过计算两个多项分布的距离来衡量它们之间的相似度。衡量多项分布的距离可以利用Hellinger Distance和Jensen-Shannon Divergence (JSD)。

### 案例1：个性化推荐
长文本-长文本的语义匹配可用于个性化推荐的任务中。在互联网应用中，当我们积累了用户大量的行为信息后，这些行为信息对应的文本内容可以组合成一篇抽象的“文档”，对该“文档”进行主题映射后获得的主题分布可以作为用户画像。例如，在个性化推荐中，我们可以将用户近期阅读的图书标题（或简介）合并成一篇长“文档”，并将该“文档” 的主题分布作为表达用户阅读兴趣的用户画像。如图5所示，通过计算每篇实时新闻的主题分布与用户画像之间的Hellinger Distance，可作为向用户推送新书的选择依据，达到个性化推荐的效果。
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure5.png)

### 应用方向：
* 推荐：根据两文档的主题分布做不同评估方法（Hellinger Distance、JSD或topmost的计算）获得文档距离或文档相似度
* 有监督的特定任务的模型训练：主题分布加入特征

## 四、实验结果
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure6.png)
`图：基于word2vec的短文本与短文本的文本相关度计算`
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure7.png)
`图：LDA模型对“美联储”百科文档的分析`
![](https://github.com/cocoa0409/ML-BasicNLP/blob/master/image/figure8.png)
`图：LDA模型对“苹果”（食物）的百科文档与“苹果”（公司）的百科文档分析`

## 五、文本匹配存在的问题
### 歧义词
* 一个相同的词在不同的语境下会有不同的语义，比如“苹果”既可以是一种水果，也可以是一家公司， 亦可以是一个品牌。TWE的Contextual Word Embedding可解歧义词问题。
### 短语匹配的结构 
* 多个词语可以按照一定的结构组合成短语，匹配两个短语需要考虑短语的结构信息。比如“机器学习”和“机器学习”是两个词顺序匹配的，而“机器学习”和“学习机器” 只有词语是匹配的，而顺序是打乱的。这两种情况的匹配程度是不一样的。选用百科词库分词可解决此问题。

## 六、遇到的坑
### 分词
**分词是中文处理的第一步，word2vec还是LDA都以分词为基础。解决分词问题主要在于词库的选取**
* 词乱导致前缀被归为长词，长词出现次数少又被忽略，所以应该尽量减少后加入的词典中词个数（“东风汽车”与“东风汽车公司”等前缀重复，但是不可直接按前缀删除（“云”与“云计算”都应该保留）
* 分词后结果会缺少部分名称无特征但有匹配标示性的名词，例如：快乐大本营、樱桃小丸子、飞天小女警、快速铁路、海底总动员
英文字母大小写不对应（.lower一下）
* jieba分词的HMM模式开启时会自动预测词语，导致词语杂乱
* word2vec分词允许词表外的词语出现，LDA分词最好仅保留词表内的词语

**最后选择的词库是百科的label表（百科链出锚文本，设置链出阀值），jieba加载这个词库后会对未出现的词按字分割，所以需要增加单字去除的逻辑。英文字符与数字等不期望出现的组合用正则表达式解决。**

### word2vec与LDA
**word2vec训练时直接调用了Spark Mllib word2vec的API：**
* run操作里有一步collect所以需要给Spark的driver节点分配足够的内存
* 主要时间消耗在mappartition上，若需改源码可从此入手
* numIteration过高时会导致词向量分布比较分散，相似度匹配（cosine similarity）的平均值较低，但不影响整体效果。
* 本地读取训练好的word2vec模型时需增加JVM Heap Size
* 由于Java带有成熟的分词包，而且能直接做下一步微服务，重训的话最好基于Java上Spark而不是scala的，否则还需要先做文本处理再倒入。

**LDA训练时分词选择spark.ml.feature.RegexTokenizer，文件预处理选择spark.ml.feature.{CountVectorizer, CountVectorizerModel}。ml包基于DataFrame，需要转成RDD才能进行mllib中的LDA的训练：**
* 由于LDA与word2vec不同，word2vec希望能给尽可能多的单词赋予词向量，而LDA考察关键字对doc的影响；所以在做LDA的分词时，仅保留词库预先的单词即可。
* 百度Famila给了一套词库，但是分词非常碎几乎不含词组，泛化能力差，本质还是分词问题。
* 主题数越高越好，但主题数过多会出现两主题下的词语分布大致相同的情况，参考百度Familia或利用word2vec做主题去重。
* 通过logPerplexity调参（k，maxIteration）
* org.apache.spark.mllib.clustering.DistributedLDAModel是包含了全部训练文本信息的模型，若只关注新文本预测，选择org.apache.spark.mllib.clustering.LocalLDAModel模型保存即可。（python不支持mllib的LocalLDAModel）
* LDA模型的输入与word2vec不同。在词库中词数过多时不可稀疏表示，所以利用CountVectorizerModel做统计。
* breeze.linalg.{ }更适合在scala里做向量运算

**目前的问题是：缺少一个对语言模型的评价标准。**

**一个可参考的解决方案：可以从新闻网站直接按类别爬下对应标题与文本（或得到文章更直接），以类别分类的精确度作为模型的衡量。**

## 七、个人评估：
**word2vec模型的长长匹配或短短匹配在处理专业术语较多的文本时效果很好，但是在处理一些修饰或比喻比较多的长文本时效果不好；**
**LDA模型的长长文本匹配问题较word2vec模型表现较差（没做主题去重）。**
**得到文章的修饰与比喻都很多，所以LDA的主题提取功能（提取主题词后直接连接主题词）配合word2vec的模型做搜索、推荐的效果会比应用单个模型更好。**

## 八、代码路径（GitHub）
* **词表生成** : /python_app/src/Token/gen_word_list_from_labeldotcsv.py（从百科锚文本表提取分词词表）
* **word2vec分词** : /python_app/src/Token/word2vec_Token.py
* **word2vec训练代码** : /scala_app/src/main/scala/Word2Vec.scala（[idea利用sbt打包scala程序为jar包 并发布到集群中测试](https://blog.csdn.net/coder__cs/article/details/79344839)）
* **word2vec词语相似度demo** : /python_app/src/Word2Vec_utlits/cal_word_similarity_demo.py	
* **word2vec短文本相似度demo** : /python_app/src/Word2Vec_utlits/cal_short_doc_distance_demo.py	
* **LDA分词** : /python_app/src/Token/LDA_Token.py	
* **LDA训练代码** : /scala_app/src/main/scala/LDA.scala（[idea利用sbt打包scala程序为jar包 并发布到集群中测试](https://blog.csdn.net/coder__cs/article/details/79344839)、[Topic Modeling with Latent Dirichlet Allocation](https://databricks-prod-cloudfront.cloud.databricks.com/public/4027ec902e239c93eaaa8714f173bcfc/3741049972324885/3783546674231782/4413065072037724/latest.html)）
* **LDA的分词预处理** : /python_app/src/LDA_utlits/gen_LDA_data_in_File.py（由于pyhton不支持mllib的LocalLDAModel，LDA的demo均由scala实现，而分词还是在python里做）-> :: 流程：python输入→文件→scala读取→运算
* **LDA主题词提取demo** : /scala_app/src/test/scala/cal_topical_words_demo.scala	
* **LDA长文本相似度demo** : /scala_app/src/test/scala/cal_docs_distance_demo.scala	