import java.io.PrintWriter
import org.apache.spark.{SparkConf, SparkContext}
import Preprocessing.Document

object SpamClassifier {
  val ks = Array(1, 3, 5, 9)

  def main(args: Array[String]): Unit = {
    java.util.Locale.setDefault(java.util.Locale.US)
    val local = args.contains("--sequential")
    val path = "data/sample.tsv"
    val start = System.nanoTime()
    val sc = if (local) None else Some(new SparkContext(new SparkConf()
      .setAppName("Spam classification").setIfMissing("spark.master", "local[2]")
      .set("spark.ui.enabled", "false")))
    try {
      val docs = sc match {
        case Some(ctx) => ctx.textFile(path).zipWithIndex().map {
          case (line, i) => Preprocessing.parse(line, i.toInt)
        }.collect().sortBy(_.id)
        case None =>
          val source = scala.io.Source.fromFile(path, "UTF-8")
          try source.getLines().zipWithIndex.map { case (s, i) => Preprocessing.parse(s, i) }.toArray
          finally source.close()
      }
      val train = docs.filter(_.split == "train")
      val test = docs.filter(_.split == "test")
      require(train.length == 6400 && test.length == 1600)
      val idf = TFIDF.fit(train)
      val out = new PrintWriter("output/metrics.txt")
      try {
        out.println(s"Train: ${train.length}, test: ${test.length}, vocabulary: ${idf.size}")
        out.println(s"Empty after cleaning (test): ${test.count(_.words.isEmpty)}")
        val majority = if (train.count(_.label == "Spam") > train.length / 2) "Spam" else "Ham"
        Evaluation.evaluate("Majority", test.map(d => (d.id.toLong, d.label, majority)), out)
        for ((name, weights) <- Seq("BoW" -> None, "TF-IDF" -> Some(idf))) {
          val before = System.nanoTime()
          val index = new KNN.Index(train, weights)
          val predictions = sc match {
            case Some(ctx) =>
              val shared = ctx.broadcast(index)
              try ctx.parallelize(test).map(d => shared.value.predict(d, ks)).collect()
              finally shared.destroy()
            case None => test.map(d => index.predict(d, ks))
          }
          require(predictions.length == test.length)
          println(f"$name index + prediction: ${(System.nanoTime() - before) / 1e9}%.2f seconds")
          for (j <- ks.indices) {
            val result = test.indices.map(i => (test(i).id.toLong, test(i).label, predictions(i)(j))).toArray
            Evaluation.evaluate(s"$name k=${ks(j)}", result, out)
          }
        }
      } finally out.close()
      println(f"Elapsed: ${(System.nanoTime() - start) / 1e9}%.2f seconds")
    } finally sc.foreach(_.stop())
  }
}
