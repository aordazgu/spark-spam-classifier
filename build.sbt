name := "spamClassifier"
version := "1.0"
scalaVersion := "2.11.8"
libraryDependencies += "org.apache.spark" %% "spark-core" % "2.4.8"
Compile / run / mainClass := Some("SpamClassifier")
Compile / run / fork := true
Compile / run / javaOptions ++= Seq("-Xmx3G", "-Dfile.encoding=UTF-8")
Test / test := (Test / runMain).toTask(" Checks").value

lazy val exportRuntime = taskKey[Unit]("Save the runtime classpath for isolated profiling runs")
exportRuntime := {
  val cp = (Compile / fullClasspath).value.files.mkString(java.io.File.pathSeparator)
  IO.write(baseDirectory.value / "work" / "classpath.txt", cp)
}
