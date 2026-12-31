import org.apache.spark.SparkConf
import org.apache.spark.serializer.JavaSerializer
import scala.io.Source
import java.io.PrintWriter
import Preprocessing.Document

// This exercises Spark's serializer and parallel prediction on the actual holdout.
// It does not start a SparkContext. The RDD parity test is a separate command.
object SerializationCheck {
  def main(args: Array[String]): Unit = {
    val docs = SpamClassifier.load(None)
    val fit = docs.filterNot(_.split == "test").map(_.copy(split="train"))
    val test = docs.filter(_.split == "test")
    val source = Source.fromFile("work/sequential/predictions.csv")
    val expected = try source.getLines().filter(_.startsWith("test,")).map { line =>
      val Array(_, method, k, id, _, predicted) = line.split(",")
      (method, k.toInt, id.toInt) -> predicted
    }.toMap finally source.close()
    require(expected.nonEmpty)
    var n = 0
    for (method <- SpamClassifier.methods) {
      val ks = expected.keys.filter(_._1 == method).map(_._2).toSet.toArray.sorted
      require(ks.nonEmpty)
      val serializer = new JavaSerializer(new SparkConf(false)).newInstance()
      val bytes = serializer.serialize(SpamClassifier.index(fit, method))
      val restored = serializer.deserialize[KNN.Index](bytes)
      val batches = test.grouped(400).toArray
      require(batches.length == 4)
      val matches = batches.par.map { batch =>
        val ser = new JavaSerializer(new SparkConf(false)).newInstance()
        val records = ser.deserialize[Array[Document]](ser.serialize(batch))
        records.foreach { d =>
          val predictions = restored.predict(d,ks)
          for (j <- ks.indices) require(expected((method,ks(j),d.id)) == predictions(j))
        }
        records.length * ks.length
      }
      n += matches.sum
    }
    require(n == expected.size)
    val result = n + " holdout predictions matched after Spark JavaSerializer round trips " +
      "and parallel Scala scoring in four batches. No SparkContext used."
    val out = new PrintWriter("output/serialization.txt")
    try out.println(result) finally out.close()
    println(result)
  }
}
