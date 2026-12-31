import java.io.{File, PrintWriter}
import org.apache.spark.{SparkConf, SparkContext, TaskContext}
import Preprocessing.Document

object SpamClassifier {
  val grid = Array(1, 3, 5, 9)
  val methods = Array("BoW", "TF-IDF")

  def load(sc: Option[SparkContext]): Array[Document] = {
    val path = "work/sample.tsv"
    val docs = sc match {
      case Some(ctx) => ctx.textFile(path, 4).map(Preprocessing.parse).collect()
      case None =>
        val source = scala.io.Source.fromFile(path, "UTF-8")
        try source.getLines().map(Preprocessing.parse).toArray finally source.close()
    }
    val sorted = docs.sortBy(_.id)
    Preprocessing.validate(sorted)
    sorted
  }

  def index(train: Array[Document], method: String): KNN.Index = {
    require(train.nonEmpty && train.forall(_.split == "train") && methods.contains(method))
    val weights = if (method == "BoW") None else Some(TFIDF.fit(train))
    new KNN.Index(train, weights)
  }

  def predict(sc: Option[SparkContext], idx: KNN.Index, query: Array[Document],
              ks: Array[Int]): Array[Array[String]] = sc match {
    case None => query.map(d => idx.predict(d, ks))
    case Some(ctx) =>
      val shared = ctx.broadcast(idx)
      try {
        val rows = ctx.parallelize(query, 4).mapPartitions { it =>
          val local = shared.value
          val partition = TaskContext.getPartitionId()
          it.map(d => (d.id, local.predict(d, ks), partition))
        }.collect().sortBy(_._1)
        require(rows.map(_._3).distinct.length == 4, "Expected four populated Spark partitions")
        require(rows.map(_._1).sameElements(query.map(_.id)), "ID mismatch after Spark collect")
        rows.map(_._2)
      } finally shared.destroy()
  }

  def experiment(sc: Option[SparkContext], docs: Array[Document], dir: File): Unit = {
    val train = docs.filter(_.split == "train")
    val valid = docs.filter(_.split == "validation")
    val test = docs.filter(_.split == "test")
    val out = new PrintWriter(new File(dir, "predictions.csv"), "UTF-8")
    val tuning = new PrintWriter(new File(dir, "selected.csv"), "UTF-8")
    tuning.println("model,k")
    out.println("stage,model,k,id,actual,predicted")
    def run(stage: String, method: String, fit: Array[Document], query: Array[Document],
            ks: Array[Int]): Array[(Int, Evaluation.Counts)] = {
      require((fit.map(_.id).toSet intersect query.map(_.id).toSet).isEmpty)
      val predictions = predict(sc, index(fit, method), query, ks)
      require(predictions.length == query.length && predictions.forall(_.length == ks.length))
      ks.indices.toArray.map { j =>
        val k = ks(j)
        val labels = predictions.map(_(j))
        query.indices.foreach { i =>
          val d = query(i)
          out.println(Seq(stage,method,k,d.id,d.label,labels(i)).mkString(","))
        }
        (k, Evaluation.score(query.map(_.label), labels))
      }
    }
    try {
      for (f <- 0 until 5; method <- methods) {
        run(s"fold$f", method, train.filter(_.fold != f), train.filter(_.fold == f), grid)
      }
      val selected = methods.map { method =>
        val scores = run("validation", method, train, valid, grid)
        val k = Evaluation.choose(valid, scores)
        tuning.println(s"$method,$k")
        println(s"$method: selected k=$k by validation F1")
        method -> k
      }
      val dev = docs.filterNot(_.split == "test").map(_.copy(split = "train"))
      for ((method, k) <- selected) {
        // k=5 is the fixed course reference, never a second tuning opportunity.
        run("test", method, dev, test, Array(k, 5).distinct)
      }
      require(!out.checkError() && !tuning.checkError())
    } finally { out.close(); tuning.close() }
  }

  def main(args: Array[String]): Unit = {
    require(args.nonEmpty && Set("sequential", "spark", "profile")(args(0)))
    val mode = args(0)
    val sc = if (mode != "spark") None else Some(new SparkContext(new SparkConf()
      .setAppName("Spam classifier parity check").setIfMissing("spark.master", "local[2]")
      .set("spark.ui.enabled","false")))
    try {
      sc.foreach(_.setLogLevel("WARN"))
      val docs = load(sc)
      if (mode == "profile") {
        val fit = docs.filterNot(_.split == "test").map(_.copy(split = "train"))
        val test = docs.filter(_.split == "test")
        val method = args(1)
        val ks = Array(args(2).toInt)
        val t = System.nanoTime()
        val result = predict(None, index(fit, method), test, ks).map(_(0))
        val seconds = (System.nanoTime() - t) / 1e9
        println("SECONDS " + seconds)
        println("PRED " + result.map(x => if (x == "Spam") "1" else "0").mkString)
      } else {
        val dir = new File("work", mode)
        dir.mkdirs()
        experiment(sc, docs, dir)
        sc.foreach { ctx =>
          val info = new PrintWriter(new File(dir, "execution.txt"))
          try info.println("Spark " + ctx.version + ", master " + ctx.master + ", 4 prediction partitions per job")
          finally info.close()
        }
      }
    } finally sc.foreach(_.stop())
  }
}
